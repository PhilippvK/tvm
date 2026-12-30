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

"""On-demand materialization shared by TIR schedules and Relay's TE schedules."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import threading

from tvm import ir, tir
from tvm.script.ir_builder import IRBuilder, tir as T

from .artifact import Artifact, artifact
from .schema import Kernel

_REGISTRY_LOCK = threading.RLock()


@dataclass(frozen=True)
class Binding:
    """One validated kernel, its import payload and process-local TIR registry name."""

    kernel: Kernel
    artifact: Artifact
    embed_import: bool = True

    def __post_init__(self):
        if self.kernel.digest != self.artifact.kernel_digest:
            raise ValueError("artifact and kernel disagree")

    @property
    def name(self):
        return "flex_" + self.artifact.key + ("" if self.embed_import else "_call")


def update(binding, a, b, acc):
    """Emit the shared contraction ABI. A value result has exactly one lane."""
    abi = binding.kernel.abi
    value = abi.passing == "value"
    access = "rw" if binding.kernel.instruction.op.reduction == "update" else "w"
    params = {
        "a": a.access_ptr("r"),
        "b": b.access_ptr("r"),
        "acc": acc.vload([0]) if value else acc.access_ptr(access),
    }
    if "lda" in abi.order:
        params.update(lda=a.strides[0].astype("int64"), ldc=acc.strides[0].astype("int64"))
    call = tir.call_extern(
        abi.accumulator if value else "void",
        binding.artifact.symbol,
        *(params[key] for key in abi.order),
    )
    return acc.vstore([0], call) if value else tir.Evaluate(call)


def _matrix_description(op):
    """Match logical row slices in the two matrices and one contiguous NK tile."""
    m, n, k, out = op.m, op.n, op.k, op.accumulator
    lda, ldc = tir.Var("lda", "int64"), tir.Var("ldc", "int64")
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("desc")
            a = T.arg("a", T.Buffer((m, k), op.lhs, strides=[lda, 1], offset_factor=1))
            b = T.arg("b", T.Buffer((n, k), op.rhs, offset_factor=1))
            c = T.arg("c", T.Buffer((m, n), out, strides=[ldc, 1], offset_factor=1))
            with T.block("root"):
                T.reads(c[0:m, 0:n], a[0:m, 0:k], b[0:n, 0:k])
                T.writes(c[0:m, 0:n])
                with T.serial(m) as i, T.serial(n) as j, T.serial(k) as r:
                    with T.block("update"):
                        vi = T.axis.spatial(m, i)
                        vj = T.axis.spatial(n, j)
                        vr = T.axis.reduce(k, r)
                        T.reads(c[vi, vj], a[vi, vr], b[vj, vr])
                        T.writes(c[vi, vj])
                        value = c[vi, vj] + a[vi, vr].astype(out) * b[vj, vr].astype(out)
                        T.buffer_store(c, value, [vi, vj])
    return builder.get()


def _broadcast_description(op, *, compact=False):
    """A K-vector times contiguous groups of independent signed lanes."""
    k = op.k
    channels = op.n > 1
    width = max(op.m, op.n)
    fresh = op.reduction == "initialize"
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("desc")
            a = T.arg("a", T.Buffer((k,) if channels else (k, width), op.lhs, offset_factor=1))
            # Retain Relay's trailing unit axis for KN weights. This avoids
            # an external buffer remap and an IndexMap in the replay trace.
            shape = (k, width) if compact else (k, width, 1)
            b = T.arg("b", T.Buffer(shape if channels else (k,), op.rhs, offset_factor=1))
            c = T.arg("c", T.Buffer((width,), op.accumulator, offset_factor=1))
            with T.block("root"):
                partial = [] if fresh else [c[0:width]]
                if channels:
                    region = b[0:k, 0:width] if compact else b[0:k, 0:width, 0]
                    T.reads(*partial, a[0:k], region)
                else:
                    T.reads(*partial, a[0:k, 0:width], b[0:k])
                T.writes(c[0:width])
                taps = T.serial(k) if k > 1 or fresh else nullcontext(0)
                with T.serial(width) as j, taps as r:
                    with T.block("update"):
                        vj = T.axis.spatial(width, j)
                        vr = T.axis.reduce(k, r) if k > 1 or fresh else 0
                        left = a[vr] if channels else a[vr, vj]
                        right = (b[vr, vj] if compact else b[vr, vj, 0]) if channels else b[vr]
                        if fresh:
                            T.reads(left, right)
                        else:
                            T.reads(c[vj], left, right)
                        T.writes(c[vj])
                        if fresh:
                            with T.init():
                                T.buffer_store(c, tir.const(0, "int32"), [vj])
                        value = c[vj] + left.astype("int32") * right.astype("int32")
                        T.buffer_store(c, value, [vj])
    return builder.get()


def _tile_description(kernel):
    if kernel.instruction.layout.rhs_order == "kn" or kernel.instruction.layout.lhs_order == "km":
        return _broadcast_description(kernel.instruction.op)
    return _description(kernel.instruction.op)


def _description(op):
    """Emit the actual varying block axes. TVM blockization drops unit bindings."""
    if op.m > 1:
        return _matrix_description(op)
    n, k, out = op.n, op.k, op.accumulator
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("desc")
            a = T.arg("a", T.Buffer((k,), op.lhs, offset_factor=1))
            b = T.arg("b", T.Buffer((n, k), op.rhs, offset_factor=1))
            c = T.arg("c", T.Buffer((n,), out, offset_factor=1))
            with T.block("root"):
                T.reads(c[0:n], a[0:k], b[0:n, 0:k])
                T.writes(c[0:n])
                rows = T.serial(n) if n > 1 else nullcontext(0)
                with rows as j, T.serial(k) as r:
                    with T.block("update"):
                        vj = T.axis.spatial(n, j) if n > 1 else 0
                        vr = T.axis.reduce(k, r) if k > 1 else 0
                        T.reads(c[vj], a[vr], b[vj, vr])
                        T.writes(c[vj])
                        value = c[vj] + a[vr].astype(out) * b[vj, vr].astype(out)
                        T.buffer_store(c, value, [vj])
    return builder.get()


@lru_cache(maxsize=64)
def _pair(binding, compact=False):
    desc = (
        _broadcast_description(binding.kernel.instruction.op, compact=True)
        if compact
        else _tile_description(binding.kernel)
    )
    if binding.kernel.instruction.op.reduction == "initialize":
        # Match the exact single block produced by TIR. Blockize lifts
        # the zero init into the outer block and marks the inner update
        # as reading its own partial sum.
        sch = tir.Schedule(desc)
        lane = sch.get_loops(sch.get_block("update"))[0]
        region = sch.get(sch.blockize(lane, preserve_unit_iters=False))
        desc = desc.with_body(
            tir.BlockRealize(
                [],
                True,
                tir.Block([], region.reads, region.writes, "root", region.body, init=region.init),
            )
        )
    root = desc.body.block
    a, b, c = [desc.buffer_map[v] for v in desc.params]
    body = update(binding, a, b, c)
    if binding.embed_import:
        body = tir.AttrStmt(
            tir.const(0, "int32"),
            "pragma_" + binding.artifact.pragma,
            tir.StringImm(binding.artifact.payload),
            body,
        )
    impl = tir.Block([], root.reads, root.writes, "root", body)
    return desc, desc.with_body(tir.BlockRealize([], True, impl))


def register(resolution, entry_id, *, compiler=None, embed_import=True):
    """Register only a selected implementation. Never overwrite another definition.

    Schedules placing the import outside unrolled loops use a distinct call-only
    implementation. In that case the caller owns the import pragma.
    """
    imported = artifact(resolution, entry_id, compiler=compiler)
    binding = Binding(resolution.profile.catalog.get(entry_id), imported, embed_import)
    publish(binding.name, *_pair(binding))
    return binding


def register_compact(binding):
    """Match a contiguous KN view with its trailing singleton axis squeezed.

    MLTWithIntrin requires variable-only indices. A trailing literal zero
    is legal for the regular Tensorize comparator but not for that rule.
    """
    if binding.kernel.instruction.layout.rhs_order != "kn":
        raise ValueError("compact view requires KN channel lanes")
    name = binding.name + "_compact"
    publish(name, *_pair(binding, True))
    return name


def publish(name, desc, impl):
    """Idempotent registration for a checked static or specialized descriptor."""
    with _REGISTRY_LOCK:
        existing = tir.TensorIntrin.get(name, allow_missing=True)
        if existing is None:
            tir.TensorIntrin.register(name, desc, impl)
        elif not (
            ir.structural_equal(existing.desc, desc) and ir.structural_equal(existing.impl, impl)
        ):
            raise ValueError(f"conflicting TensorIntrin definition for {name}")


def _zero_tile(region):
    """Canonical serial zero loop lifted by Blockize for one output slice."""
    dtype = region.region[-1].min.dtype
    zero, lanes = tir.const(0, dtype), tir.const(int(region.region[-1].extent), dtype)
    i, v = tir.Var("i", dtype), tir.Var("v", dtype)
    indices = [r.min for r in region.region]
    indices[-1] += v
    point = tir.BufferRegion(
        region.buffer, [ir.Range.from_min_extent(idx, tir.const(1, dtype)) for idx in indices]
    )
    store = tir.BufferStore(region.buffer, tir.const(0, "int32"), indices)
    axis = tir.IterVar(ir.Range(zero, lanes), v, tir.IterVar.DataPar)
    block = tir.Block([axis], [], [point], "init", store)
    return tir.For(i, zero, lanes, tir.ForKind.SERIAL, tir.BlockRealize([i], True, block))


def _overwrites_tile(block, impl, width):
    """Match the actual call, destination region and initializer, independent of names."""
    if len(block.match_buffers) != 3 or len(block.reads) != 2 or len(block.writes) != 1:
        return False
    output = block.writes[0]
    regions = [view.source for view in block.match_buffers]
    if (
        not output.region
        or output.buffer.dtype != "int32"
        or any(not isinstance(r.extent, tir.IntImm) for r in output.region)
        or [int(r.extent) for r in output.region] != [1] * (len(output.region) - 1) + [width]
        or not ir.structural_equal(regions, [*block.reads, output])
        or any(r.buffer.data.same_as(output.buffer.data) for r in block.reads)
        or any(
            int(v.dom.extent) != 1 for v in block.iter_vars if v.iter_type == tir.IterVar.CommReduce
        )
        or not ir.structural_equal(block.init, _zero_tile(output))
    ):
        return False
    # Tensorize binds each ABI argument to a view of the scheduled buffer.
    # Its offsets can be int64 even when the intrinsic used int32 indices.
    variables = {}
    for arg, view in zip(impl.params, block.match_buffers):
        buf = impl.buffer_map[arg]
        variables[buf.data] = view.buffer.data
        variables[buf.elem_offset] = view.buffer.elem_offset
    expected = tir.stmt_functor.ir_transform(impl.body.block.body, None, variables.get, ["tir.Var"])
    return ir.structural_equal(block.body, expected)


def remove_overwritten_init(mod, binding):
    """Remove a redundant outer init only after replay of a full-K write-only tile.

    TVM 0.18 tensorizes the body and keeps the original block's lifted init.
    Keep the raw trace replayable and refuse any unexpected call or zero loop.
    """
    kernel = binding.kernel
    if kernel.instruction.op.reduction != "initialize":
        return mod
    _, impl = _pair(binding)
    matched = 0

    def rewrite(block):
        nonlocal matched
        if block.init is None or not _overwrites_tile(
            block, impl, max(kernel.instruction.op.m, kernel.instruction.op.n)
        ):
            return None
        matched += 1
        return tir.Block(
            block.iter_vars,
            block.reads,
            block.writes,
            block.name_hint,
            block.body,
            alloc_buffers=block.alloc_buffers,
            match_buffers=block.match_buffers,
            annotations=block.annotations,
        )

    fn = mod["main"]
    body = tir.stmt_functor.ir_transform(fn.body, None, rewrite, ["tir.Block"])
    if matched != 1:
        raise ValueError("expected one complete initializing broadcast tile")
    result = mod.clone()
    result.update_func(result.get_global_var("main"), fn.with_body(body))
    return result


def tensorized_tile(binding):
    """A complete contraction tile for independent correctness checks or measurement."""
    desc = _tile_description(binding.kernel)
    schedule = tir.Schedule(ir.IRModule({"main": desc.with_attr("global_symbol", "flex_tile")}))
    loop = schedule.get_loops(schedule.get_block("update"))[0]
    schedule.tensorize(
        loop, binding.name, preserve_unit_iters=binding.kernel.instruction.op.reduction == "update"
    )
    if not binding.embed_import:
        schedule.annotate(
            schedule.get_block("root"),
            "pragma_" + binding.artifact.pragma,
            binding.artifact.payload,
        )
    return remove_overwritten_init(schedule.mod, binding)
