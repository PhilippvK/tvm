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

"""Trusted CPU objects, update adapters and register-block geometry.

A serialized entry contains only data. The embedding application binds a
generator or an imported-object verifier to that exact data using library.bind.
No profile can choose a compiler command, Python import or ELF file.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Callable, Optional, Tuple

from .library import _resolve
from .schema import Layout


@dataclass(frozen=True)
class NativeCode:
    """Trusted implementation hooks. Object generation operates on one named slot.

    body and preamble emit C for a fixed-size update. A panel calls a linked
    object directly. Imported objects supply verify without assemble. verify
    must reject unknown formats, symbols and ABIs by raising ValueError.
    """

    body: Optional[Callable] = None
    preamble: Optional[Callable] = None
    assemble: Optional[Callable] = None
    verify: Optional[Callable] = None

    def __call__(self, entry):
        if self.body is None:
            raise ValueError("full-reduction panels use a native object")
        return self.body(entry)


def check_code(entry, code):
    if not isinstance(code, NativeCode):
        raise ValueError("expected trusted native code")
    native = entry.native
    if (
        (code.body is None) != entry.is_panel
        or (entry.is_panel and code.preamble is not None)
        or callable(code.verify) != bool(native.library)
        or callable(code.assemble) != bool(native.library and entry.object_sha256 is None)
        or any(
            hook is not None and not callable(hook)
            for hook in (code.body, code.preamble, code.assemble, code.verify)
        )
    ):
        raise ValueError("native code and object requirements disagree")


def check_shape(entry):
    """The supported layouts and ABIs are properties of the lowering algorithms."""
    native, abi, insn, options = entry.native, entry.abi, entry.instruction, entry.options
    op = insn.op
    extents = (op.m, op.n, op.k)
    leaf = entry.leaf
    if (
        (op.lhs, op.rhs, op.accumulator) != ("int8", "int8", "int32")
        or entry.implementation.mode != "kernel"
        or entry.requirements.kinds != ("llvm",)
        or entry.requirements.runtimes != ("cpp",)
        or abi.passing != "pointer"
        or leaf.extent != "fixed"
        or leaf.granule != 1
        or leaf.alignment != 1
        or leaf.step
        or leaf.prefix
        or any(d % i for d, i in zip(extents, native.tile))
        or options.loop
        or options.explicit_unroll
        or options.interleave
        or options.vectorize
        or options.inline != "never"
    ):
        raise ValueError("invalid native instruction, register geometry or ABI")
    if entry.is_panel:
        if (
            not native.library
            or op.reduction != "initialize"
            or op.kind != "gemm"
            or abi.order != ("a", "b", "acc", "k", "ldc")
            or insn.layout != Layout(strides="strided")
            or not options.row_group
            or not options.unroll
            or native.required_call
            or op.k * options.unroll > leaf.maximum
        ):
            raise ValueError("invalid full-reduction panel contract")
        return
    strided = abi.order == ("a", "b", "acc", "lda", "ldc")
    if (
        op.reduction != "update"
        or native.pack_symbol
        or options.row_group
        or options.unroll
        or not leaf.minimum <= op.k <= leaf.maximum
        or (strided and (op.kind != "gemm" or insn.layout != Layout(strides="strided")))
        or (
            not strided
            and (
                op.kind != "multi_dot" or insn.layout != Layout() or abi.order != ("a", "b", "acc")
            )
        )
    ):
        raise ValueError("invalid fixed-size native update")


def preamble(entry):
    """Return includes and declarations supplied by the bound C adapter."""
    code = _resolve(entry)
    if code.preamble is None:
        return (), ()
    headers, declarations = code.preamble(entry)
    return tuple(headers), tuple(declarations)


@dataclass(frozen=True)
class RegisterPanel:
    """Physical shape used by dense lowering, patch generation and schedule search."""

    m: int
    n: int
    step: int
    unroll: int
    blocking: Tuple[int, ...]
    symbol: Optional[str]
    pack_symbol: Optional[str]
    minimum: int
    maximum: int

    def fits(self, m, n, k):
        return (
            all(
                type(d) is int and d > 0 and d % unit == 0
                for d, unit in ((m, self.m), (n, self.n), (k, self.step * self.unroll))
            )
            and self.minimum <= k <= self.maximum
        )


def panel_for(entry):
    """Project a verified descriptor to physical loop bounds, without generating code."""
    if not entry.is_panel:
        raise ValueError("expected a full-reduction native panel")
    _resolve(entry)
    native = entry.native
    op = entry.instruction.op
    extents = (op.m, op.n, op.k)
    return RegisterPanel(
        *extents,
        entry.options.unroll,
        tuple(d // i for d, i in zip(extents, native.tile)),
        native.symbol,
        native.pack_symbol,
        entry.leaf.minimum,
        entry.leaf.maximum,
    )


def link_objects(entries, supplied):
    """Generate only requested objects and recheck all imported or generated slots."""
    groups = defaultdict(list)
    policies = {}
    owners = {}
    for entry in entries:
        native = entry.native
        if not native:
            continue
        code = _resolve(entry)
        if not native.library:
            continue
        key = native.library
        policy = (code.assemble, code.verify, entry.object_sha256)
        if policies.setdefault(key, policy) != policy:
            raise ValueError(f"{key}: conflicting native object sources")
        # The same symbol can serve several outer row groups. A packing
        # transform can additionally be shared across output widths.
        op = entry.instruction.op
        symbols = (
            (
                native.symbol,
                (
                    key,
                    "kernel",
                    entry.abi,
                    entry.instruction,
                    entry.options.unroll,
                    native.tile,
                    native.pack_symbol,
                ),
            ),
            (native.pack_symbol, (key, "pack", op.lhs, op.m, op.k)),
        )
        for symbol, contract in symbols:
            if symbol and owners.setdefault(symbol, contract) != contract:
                raise ValueError(f"{symbol}: conflicting native symbol contracts")
        groups[key].append(entry)
    if set(supplied) != {slot for slot, (_, _, digest) in policies.items() if digest}:
        raise ValueError("missing or unexpected native object")
    result = {}
    for key in sorted(groups):
        assemble, verify, digest = policies[key]
        group = tuple(sorted(groups[key], key=lambda entry: entry.id))
        data = supplied[key] if digest else assemble(group)
        if not isinstance(data, bytes) or not data or digest and sha256(data).hexdigest() != digest:
            raise ValueError(f"{key}: incorrect native object digest or payload")
        verify(group, data)
        result[key] = data
    return MappingProxyType(result)
