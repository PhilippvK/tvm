# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Verify opaque FLEX calls in scheduled TIR, including schedules without a trace."""

from collections import Counter
from dataclasses import dataclass
from math import prod
from typing import Optional, Tuple

from tvm import tir
from tvm.flex.intrin.artifact import lookup_symbols
from tvm.flex.intrin.schema import Kernel
from tvm.flex.target import resolve
from ..space.blocks import annotations


def _integer(value):
    return int(value) if isinstance(value, (int, tir.IntImm)) else None


def _name(call):
    return getattr(call.op, "name", "") if isinstance(call, tir.Call) else ""


def _external(node):
    if _name(node) in ("tir.call_extern", "tir.call_pure_extern") and node.args:
        return getattr(node.args[0], "value", None)
    return None


@dataclass(frozen=True)
class View:
    """Declared storage geometry. Alignment is a buffer property, not a measured address."""

    shape: Tuple[Optional[int], ...]
    alignment: int
    scope: str
    stride: Optional[int]
    row_stride: Optional[int]


def _view(buffer):
    shape = tuple(_integer(x) for x in buffer.shape)
    strides = tuple(_integer(x) for x in buffer.strides)
    row = None
    if len(shape) > 1:
        row = strides[-2] if strides else shape[-1]
    return View(shape, buffer.data_alignment, buffer.scope(), strides[-1] if strides else 1, row)


@dataclass(frozen=True)
class Site:
    """One emitted operation. Names and artifact integrity are for auditing only."""

    entry: Kernel
    integrity: str
    views: Tuple[View, View, View]
    loops: Tuple[Tuple[int, Optional[int]], ...]
    conditional: bool
    invocations: Optional[int]
    writes_acc: bool

    @property
    def kernel(self):
        return self.entry.id

    @property
    def passing(self):
        return self.entry.abi.passing

    @property
    def k(self):
        return self.entry.instruction.op.k

    @property
    def n(self):
        return self.entry.instruction.op.n


@dataclass(frozen=True)
class Initialization:
    """An explicit constant initializer skipped by TVM's per-store extractor."""

    dtype: str
    invocations: Optional[int]


@dataclass(frozen=True)
class Analysis:
    """Planned reductions have no emitted work until the postprocessor runs."""

    sites: Tuple[Site, ...]
    planned: Tuple[str, ...]
    unrelated_calls: int
    initializations: Tuple[Initialization, ...]


def _conditional(node):
    if isinstance(node, tir.BlockRealize):
        return _integer(node.predicate) != 1
    return (
        isinstance(node, (tir.IfThenElse, tir.Select, tir.While))
        or _name(node) == "tir.if_then_else"
    )


def _site(entry, artifact, call, stack, buffers):
    abi = entry.abi
    value = abi.passing == "value"
    if (
        _name(call) != "tir.call_extern"
        or len(call.args) != 4
        or call.dtype != (abi.accumulator if value else "")
    ):
        raise ValueError("unexpected FLEX call ABI")
    if not value and not isinstance(stack[-1], tir.Evaluate):
        raise ValueError("pointer update requires a statement")
    op = entry.instruction.op
    args = dict(zip(abi.order, call.args[1:]))
    sources = dict(buffers)
    for node in stack:
        if isinstance(node, tir.Block):
            for buffer in node.alloc_buffers:
                sources[buffer.data] = buffer
            for binding in node.match_buffers:
                buffer = binding.source.buffer
                sources[binding.buffer.data] = sources.get(buffer.data, buffer)

    views = []
    for name, dtype, length in (
        ("a", abi.lhs, op.m * op.k),
        ("b", abi.rhs, op.n * op.k),
        ("acc", abi.accumulator, op.m * op.n),
    ):
        arg = args[name]
        if name == "acc" and value:
            if not isinstance(arg, tir.BufferLoad) or arg.dtype != dtype:
                raise ValueError("missing accumulator read")
            data = arg.buffer.data
        else:
            if (
                _name(arg) != "tir.tvm_access_ptr"
                or len(arg.args) != 5
                or arg.args[0].dtype != dtype
                or _integer(arg.args[3]) != length
                or _integer(arg.args[4]) != (3 if name == "acc" else 1)
            ):
                raise ValueError("unexpected FLEX access pointer ABI")
            data = arg.args[1]
        source = sources.get(data)
        if source is None or source.dtype != dtype or source.scope() != entry.requirements.scope:
            raise ValueError("missing or incompatible source storage")
        views.append(_view(source))

    loops, conditional, count = _nest(stack)
    writes = not value or _owns_store(stack[-1], call)
    return Site(entry, artifact.integrity, tuple(views), loops, conditional, count, writes)


def _nest(stack):
    loops = tuple((int(n.kind), _integer(n.extent)) for n in stack if isinstance(n, tir.For))
    conditional = any(_conditional(n) for n in stack)
    count = None
    if not conditional and all(extent is not None for _, extent in loops):
        count = prod(extent for _, extent in loops)
    return loops, conditional, count


def _check_trace(trace, artifacts):
    if trace is None:
        return
    names, digests = [], []
    for inst in trace.insts:
        if inst.kind.name == "Tensorize" and str(inst.attrs[0]).startswith("flex_"):
            names.append(str(inst.attrs[0]).removesuffix("_call"))
        if inst.kind.name == "Annotate" and str(inst.attrs[0]) == "flex.artifact_digest":
            digests.append(str(inst.inputs[-1]))
    if names and Counter(names) != Counter("flex_" + a.key for a in artifacts):
        raise ValueError("tensorization trace disagrees with emitted FLEX calls")
    if digests and Counter(digests) != Counter(a.integrity for a in artifacts):
        raise ValueError("trace digest disagrees with FLEX payloads")


def _owns_store(store, call):
    if not isinstance(store, tir.BufferStore) or not store.value.same_as(call):
        return False
    return any(
        isinstance(arg, tir.BufferLoad)
        and arg.buffer.same_as(store.buffer)
        and len(arg.indices) == len(store.indices)
        and all(
            i.same_as(j) or (isinstance(i, tir.IntImm) and _integer(j) == int(i))
            for i, j in zip(arg.indices, store.indices)
        )
        for arg in call.args[1:]
    )


def analyze(sch, state, *, trace=None):
    """Return diagnostics and a private function for extraction of residual ordinary stores."""
    func = sch.mod["main"]
    buffers = {b.data: b for b in func.buffer_map.values()}
    imports, calls, planned, initialized, stack = [], [], [], [], []
    unrelated = 0
    inits = []

    def record_import(key, value):
        payload = getattr(value, "value", str(value))
        if "flex_uk_" in payload:
            imports.append((key, payload))

    def pre(node):
        nonlocal unrelated
        if isinstance(node, tir.Block):
            ann = node.annotations
            if "flex.kernel_id" in ann or "flex.kernel_digest" in ann:
                key = str(ann.get("flex.kernel_id", ""))
                entry = state.profile.catalog.get(key)
                expected = annotations(entry, state.runtime.mode)
                if (
                    any(str(ann.get(k, "")) != v for k, v in expected.items())
                    or entry.family not in state.enabled
                ):
                    raise ValueError("kernel metadata disagrees with the target catalog")
                reduction = any(iv.iter_type == tir.IterVar.CommReduce for iv in node.iter_vars)
                (planned if reduction else initialized).append(key)
                if (
                    not reduction
                    and isinstance(node.body, tir.BufferStore)
                    and isinstance(node.body.value, (tir.IntImm, tir.FloatImm))
                ):
                    inits.append(Initialization(node.body.buffer.dtype, _nest(stack)[2]))
        if isinstance(node, tir.For):
            for k in ("pragma_import_c", "pragma_import_llvm"):
                if k in node.annotations:
                    record_import(k, node.annotations[k])
        if isinstance(node, tir.AttrStmt) and node.attr_key in (
            "pragma_import_c",
            "pragma_import_llvm",
        ):
            record_import(node.attr_key, node.value)
        name = _external(node)
        if name and name.startswith("flex_uk_"):
            calls.append((name, node, tuple(stack)))
        elif name:
            unrelated += 1
        stack.append(node)

    def post(node):
        stack.pop()
        # A plain accumulator update has exactly one owner. For an enclosing
        # epilogue, retain its computation but suppress the opaque read.
        if isinstance(node, tir.BufferStore):
            if (_external(node.value) or "").startswith("flex_uk_") and _owns_store(
                node, node.value
            ):
                return tir.Evaluate(0)
        if (_external(node) or "").startswith("flex_uk_") and node.dtype in ("float32", "int32"):
            if not _owns_store(stack[-1], node):
                # A literal could fold the epilogue to a constant and make TVM
                # skip the store. A leaf without operands preserves the outer work.
                return tir.call_pure_extern(node.dtype, "residual_input")
        return None

    residual = tir.stmt_functor.ir_transform(func.body, pre, post)
    matches = lookup_symbols(state, (name for name, _, _ in calls))
    artifacts = [matches[name][1] for name, _, _ in calls]
    expected = {("pragma_" + a.pragma, a.payload) for a in artifacts}
    if Counter(imports) != Counter(expected):
        raise ValueError("missing, conflicting or unused FLEX import payload")
    _check_trace(sch.trace, artifacts)
    if trace is not None:
        _check_trace(trace, artifacts)
    sites = tuple(_site(*matches[name], call, path, buffers) for name, call, path in calls)
    if Counter(initialized) - Counter(s.kernel for s in sites):
        raise ValueError("missing kernel after reduction initialization")
    return Analysis(sites, tuple(planned), unrelated, tuple(inits)), func.with_body(residual)


def inspect(sch, target):
    """Read the actual emitted calls. Do not register any new TensorIntrin."""
    return analyze(sch, resolve(target))[0]
