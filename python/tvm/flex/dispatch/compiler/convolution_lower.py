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

"""Bind scheduled position groups to the original graph without materializing views.

Schedule first, compact the scheduled buffers with TVM's normal TIR passes,
then resolve the virtual image, parameter and output coordinates. Only buffer
addresses, padding, alignment and the worker envelope change at this boundary.
"""
from math import prod

import tvm
from tvm import tir

from . import crt_lower, patch_panel
from .auto_dense import _drop_overwritten_zero
from .convolution_rules import symbols
from .convolution_tile import PATCH, PRODUCT, STORE
from .parallel import group_plan


def _compact(s, mod):
    if not s.update:
        # The arithmetic constructor supplies an exact zero, and the admitted
        # prefix cannot rewrite it. A full overwrite consumes no prior C.
        mod = tvm.IRModule({"main": _drop_overwritten_zero(mod["main"], PRODUCT)})
    tx = tir.transform
    passes = [
        tx.LowerInitBlock(),
        tx.PlanAndUpdateBufferAllocationLocation(),
        tx.ConvertBlocksToOpaque(),
        tx.CompactBufferAllocation(),
        tx.LowerMatchBuffer(),
        tx.Simplify(),
        tx.LowerOpaqueBlock(),
        tx.FlattenBuffer(),
        tx.Simplify(),
    ]
    return tvm.transform.Sequential(passes)(mod)["main"]


class _View:
    """Map a padded, signed logical patch to true image indices, including tails."""

    def __init__(self, s, buffers, group):
        self.s = s
        self.x, self.b, *_, self.y = buffers
        self.first = group * s.m
        self.a = s.work.attributes
        self.nhwc = self.a["data_layout"] == "NHWC"
        sh = s.work.inputs[0].shape
        _, self.h, self.w, self.c = sh if self.nhwc else (sh[0], *sh[2:], sh[1])
        _, self.oh, self.ow, _ = s.work.outputs[0].shape
        self.count = prod(s.work.outputs[0].shape[:-1])
        self.real = prod(self.a["kernel_size"]) * self.c

    def position(self, row):
        return (row // (self.oh * self.ow), row // self.ow % self.oh, row % self.ow)

    def coordinates(self, index):
        lane, r = index // self.s.k, index % self.s.k
        row = self.first + lane
        batch, oy, ox = self.position(row)
        top, left, _, _ = self.a["padding"]
        sy, sx = self.a["strides"]
        dy, dx = self.a["dilation"]
        kh, kw = self.a["kernel_size"]
        if self.s.geometry or self.s.spec.order == "HWI":
            tap, channel = r // self.c, r % self.c
        else:
            tap, channel = r % (kh * kw), r // (kh * kw)
        y = oy * sy - top + tap // kw * dy
        x = ox * sx - left + tap % kw * dx
        ok = tir.all(row < self.count, y >= 0, y < self.h, x >= 0, x < self.w)
        return ok, batch, y, x, channel

    def load(self, index):
        ok, b, h, w, c = self.coordinates(index)
        read = tir.BufferLoad(self.x, [b, h, w, c] if self.nhwc else [b, c, h, w])
        value = tir.if_then_else(ok, read, tir.const(self.s.pad, "int8"))
        if self.real != self.s.k:
            value = tir.if_then_else(index % self.s.k < self.real, value, tir.const(0, "int8"))
        return value

    def offset(self, index):
        if not self.nhwc or self.real != self.s.k:
            raise ValueError("contiguous NHWC slices required for this view")
        ok, b, h, w, c = self.coordinates(index)
        flat = ((b * self.h + h) * self.w + w) * self.c + c
        return tir.if_then_else(ok, flat, -1)

    def store(self, index, value, finish):
        g = self.s.geometry
        if g.lanes == "channels":
            row, oc = self.first, index
        else:
            row, oc = self.first + index % g.width, index // g.width
        dest = (*self.position(row), oc)
        if finish:
            value = finish(value, dest)
        result = tir.BufferStore(self.y, value, dest)
        if g.lanes == "positions" and g.rows % g.width:
            result = tir.IfThenElse(row < g.rows, result, None)
        return result


def _scratch(ib, s):
    """Match the *compacted* extents exactly. Add alignment slack only here."""
    g = s.geometry
    storage = {}

    def alloc(name, dtype, elements, capacity):
        buf = ib.allocate(dtype, capacity, name=name, scope="global").asobject()
        base = 0
        if g and g.alignment > 1:
            helper = "acc" if dtype == "int32" else "prefix"
            base = ib.let(
                name + "_base",
                tir.call_pure_extern(
                    "int32", f"flex_crt_{helper}{g.alignment}", buf.access_ptr("r")
                ),
            )
        storage[name] = (buf, base, elements)

    if g:
        if s.access == "local":
            alloc(PATCH, "int8", s.m * s.k, g.panel_bytes)
        alloc(PRODUCT, "int32", g.width, g.accumulator_words)
        if g.output_tile:
            alloc(STORE, "int8", s.finish.rows * s.finish.columns, g.output_tile)
    elif s.entry.native.pack_symbol:
        alloc(PATCH, "int8", s.m * s.k, s.m * s.k)
    return storage


def _instantiate(ib, s, fn, v, finish, *, tile=None):
    inputs = [fn.buffer_map[x] for x in fn.params]
    a, b, *params, y = inputs
    g = s.geometry
    allocations = _scratch(ib, s)
    analyzer = tvm.arith.Analyzer()
    views = {b.data: (v.b, 0)}
    if not g:
        # Full-K fusion writes the same strided INT32 panel to a private tile.
        # The public graph output has a different dtype and remains untouched here.
        views[y.data] = (v.y, v.first * s.n) if tile is None else (tile.asobject(), 0)
        if s.access == "local":
            patch = ib.allocate("int8", s.m * s.k, name="image_patch", scope="local")
            patch_panel.emit_patch(ib, s.work, s.spec, v.x, patch, v.first, s.m)
            views[a.data] = (patch.asobject(), 0)
        else:
            views[a.data] = (v.x, v.first * s.k)
    elif s.access == "view":
        views[a.data] = (v.x, v.offset(tir.const(0, "int32")))
    elif s.pack:
        views[a.data] = (v.x, 0)
    if s.finish and s.finish.scatter:
        views[y.data] = (v.y, v.first * s.n)

    def identify(node):
        if isinstance(node, tir.Allocate):
            name = node.buffer_var.name
            if name not in allocations:
                raise ValueError(f"unplanned convolution scratch {name}")
            buf, base, count = allocations.pop(name)
            if buf.dtype != node.dtype or prod(map(int, node.extents)) != count:
                raise ValueError(f"unexpected compacted extent for {name}")
            views[node.buffer_var] = (buf, base)

    def rewrite(node):
        if isinstance(node, tir.Allocate):
            return node.body
        if isinstance(node, tir.DeclBuffer):
            return node.body
        if isinstance(node, tir.BufferLoad):
            (index,) = node.indices
            if node.buffer.data.same_as(a.data):
                return v.load(index)
            if params and node.buffer.data.same_as(params[0].data):
                field = analyzer.simplify(index % 4)
                if not isinstance(field, tir.IntImm):
                    raise ValueError("expected an invariant Q31 field")
                return finish(index // 4)[int(field)]
            buf, base = views[node.buffer.data]
            return tir.BufferLoad(buf, [index + base])
        if isinstance(node, tir.BufferStore):
            (index,) = node.indices
            if node.buffer.data.same_as(y.data):
                if g:
                    return v.store(index, node.value, finish)
                # The update has been decomposed. This is the unique zero
                # initialization of each accumulator before its first K tile.
                if not isinstance(node.value, tir.IntImm) or int(node.value) != 0:
                    raise ValueError("unexpected partial reduction initializer")
                dest = (*v.position(v.first + index // s.n), index % s.n)
                return tir.BufferStore(v.y, node.value, dest)
            buf, base = views[node.buffer.data]
            return tir.BufferStore(buf, node.value, [index + base])
        if not isinstance(node, tir.Call):
            return None
        if node.op.name == "tir.tvm_access_ptr":
            typ, data, index, length, mask = node.args
            if s.finish and not s.finish.scatter and data.same_as(y.data):
                return v.y.access_ptr("w", offset=v.first * s.n + index // g.width)
            if data not in views:
                raise ValueError("undeclared tensorized memory access")
            buf, base = views[data]
            if (s.local_panel or tile is not None) and data.same_as(y.data):
                # The last row ends at this tile's last column. A whole
                # row stride here would extend beyond the final group.
                length = tir.const((s.m - 1) * s.n + s.entry.instruction.op.n, "int64")
            return tir.Call(node.dtype, node.op, [typ, buf.data, base + index, length, mask])
        if node.op.name == "tir.call_extern":
            symbol, *args = node.args
            if (s.local_panel or tile is not None) and symbol.value == s.product:
                # Match-buffer compaction may narrow a constant ldc to
                # the index type. Restore the declared panel ABI.
                args[-1] = args[-1].astype("int64")
            if s.pack and symbol.value == s.pack.function(s.pad):
                if len(args) != s.pack.rows + 2:
                    raise ValueError("unexpected gather ABI")
                args = args[:2] + [v.offset(i) for i in args[2:]]
            if s.finish and not s.finish.scatter and symbol.value == s.finish.symbol:
                args[2] = tir.const(s.n, "int32")
            return tir.Call(node.dtype, node.op, [symbol, *args])

    body = tir.stmt_functor.ir_transform(
        fn.body,
        identify,
        rewrite,
        ["tir.Allocate", "tir.DeclBuffer", "tir.BufferLoad", "tir.BufferStore", "tir.Call"],
    )
    if allocations:
        raise ValueError("missing scheduled private buffer")
    ib.emit(body)


def lower(ex, s, mod):
    """Use only the selected deployment's constants, worker mask and leaf definitions."""
    task = s.task
    original = ex.tasks[task.id].dispatched[0]
    func = original["main"]
    buffers = [func.buffer_map[v] for v in func.params]
    g = s.geometry
    if g:
        crt_lower._check_input(ex, task, original)
        finish = crt_lower._replay_finish(ex, task, original, s.work, s.spec)
        launch = s.spec.launch
        shape = g.weight_shape
    else:
        expected = group_plan(
            ex.assessment.resolution,
            ex.study.snapshot.resources,
            task.kernel.id,
            task.execution.cpu_ids,
        )
        if task.execution != expected or task.id != f"{task.kernel.id}.fixed.{task.digest[:16]}":
            raise ValueError("stale worker policy")
        finish = None
        if "fusion" in task.options:
            from .epilogue import panel_finish

            finish = panel_finish(original)
        if (
            len(buffers) < 4
            or (not finish and len(buffers) != 4)
            or tuple(map(int, buffers[2].shape)) != (s.n,)
            or buffers[2].dtype != "int32"
        ):
            raise ValueError("expected an offline correction vector")
        launch = task.execution.threads
        shape = s.spec.storage(s.work)[1]
    shapes = (s.work.inputs[0].shape, shape, s.work.outputs[0].shape)
    types = ("int8", "int8", "int8" if "fusion" in task.options else "int32")
    if any(
        buf.strides or tuple(map(int, buf.shape)) != shape or buf.dtype != dtype
        for buf, shape, dtype in zip(buffers[:2] + buffers[-1:], shapes, types)
    ):
        raise ValueError("unexpected convolution buffers")
    fn = _compact(s, mod)
    ib = tir.ir_builder.create()
    kind = "parallel" if launch else "serial"
    with ib.for_range(0, s.groups if g else launch, name="worker", kind=kind) as worker:
        if g:
            _instantiate(ib, s, fn, _View(s, buffers, worker), finish)
        else:
            count = s.groups // launch
            tile = ib.allocate("int32", s.m * s.n, name="accum", scope="local") if finish else None
            with ib.for_range(0, count, name="group") as group:
                view = _View(s, buffers, worker * count + group)
                _instantiate(ib, s, fn, view, None, tile=tile)
                if finish:
                    patch_panel.emit_epilogue(
                        ib, s.work, s.m, view.first, tile, buffers[2], view.y, finish
                    )
                elif s.pad:
                    y, corr = map(ib.buffer_ptr, (view.y, buffers[2]))
                    with ib.for_range(0, s.m, name="position") as row:
                        with ib.for_range(0, s.n, name="channel") as ch:
                            dest = (*view.position(view.first + row), ch)
                            y[dest] = y[dest] + corr[ch]
    body = ib.get()
    if g:
        if launch:
            body = tir.For(
                body.loop_var,
                body.min,
                body.extent,
                body.kind,
                body.body,
                annotations={"tir.parallel_num_tasks": launch},
            )
        body = crt_lower._imports(body, g, s.pad, s.artifact)
    elif s.update:
        body = tir.AttrStmt(
            tir.const(0, "int32"),
            "pragma_" + s.artifact.pragma,
            tir.StringImm(s.artifact.payload),
            body,
        )
    func = func.with_body(body)
    if not g:
        func = func.with_cpu_affinity(task.execution.cpu_ids)
    result = tvm.IRModule({"main": func})
    if symbols(result) != s.symbols:
        raise ValueError("unexpected bound symbols")
    return result


def fixed_update(ex, s):
    """Deterministic OC-major tiling of partial sums without a tuning record."""
    from .convolution_tile import arithmetic

    if s.geometry or not s.update:
        raise ValueError("expected a native patch update")
    sch = tir.Schedule(arithmetic(s, "fixed"))
    op = s.entry.instruction.op
    block = sch.get_block(PRODUCT)
    i, j, r = sch.get_loops(block)
    oc, ni = sch.split(j, [None, op.n])
    ro, ri = sch.split(r, [None, op.k])
    if op.m == 1:
        sch.reorder(i, oc, ro, ni, ri)
        tile = sch.blockize(ni)
    else:
        sch.reorder(oc, ro, i, ni, ri)
        tile = sch.blockize(i)
    sch.decompose_reduction(tile, ro)
    sch.tensorize(tile, s.name)
    return lower(ex, s, sch.mod)
