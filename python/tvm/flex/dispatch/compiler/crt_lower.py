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

"""Checked TIR for CRT contractions with a private row per active task."""

import tvm
from tvm import relay, tir

from ...intrin.artifact import artifact
from .crt import packed, validate

_PREFIX = """
#ifndef TVM_FLEX_CRT_ALIGN16
#define TVM_FLEX_CRT_ALIGN16
#include <stdint.h>
static inline int32_t flex_crt_prefix16(int8_t* p) {
  return (int32_t)((0u - (uintptr_t)p) & 15u);
}
#endif
"""


def check_operands(ex, task, call, arrays, args):
    """Regenerate the packed constant when installing the chosen implementation."""
    work = ex.assessment.report.workloads[call.workload_id]
    _, g, _ = validate(ex.assessment.resolution, ex.study.snapshot.resources, task, work)
    if len(args) != 2 or type(args[0]) is not int or args[0] != 0:
        raise ValueError("unexpected CRT data binding")
    if not g.packing:
        valid = type(args[1]) is int and args[1] == 1
    else:
        expected = packed(work, g, arrays[call.arguments[1].source])
        valid = isinstance(args[1], relay.Constant) and tvm.ir.structural_equal(args[1], expected)
    if not valid:
        raise ValueError("stale CRT weight bytes")


def lower(ex, task, original):
    from .extraction import _tir_digest

    if (
        _tir_digest(original) != task.tir
        or not ex.config.get("tir.aot_preserve_parallel_for")
        or not ex.config.get("tir.aot_require_parallel_num_tasks")
        or ex.config.get("tir.max_stack_alloca") != task.options.get("tir.max_stack_alloca")
        or ex.executor.name != "aot"
        or ex.runtime.name != "crt"
        or ex.target.kind.name != "c"
    ):
        raise ValueError("stale CRT input TIR or parallel codegen policy")
    work = ex.assessment.report.workloads[task.bindings[0].workload]
    state = ex.assessment.resolution
    spec, g, entry = validate(state, ex.study.snapshot.resources, task, work)
    dot = artifact(state, entry.id) if entry else None
    tile = entry.instruction.op.k if entry else None
    fn = _program(original["main"], work, spec, g, dot, tile)
    return tvm.IRModule({"main": fn})


def _program(fn, work, spec, g, dot, tile):
    buffers = [fn.buffer_map[v] for v in fn.params]
    w_shape = (g.outputs, g.stride) if g.packing else work.inputs[1].shape
    shapes = (work.inputs[0].shape, w_shape, work.outputs[0].shape)
    if len(buffers) != 3 or any(
        b.strides or tuple(map(int, b.shape)) != shape or b.dtype != dtype
        for b, shape, dtype in zip(buffers, shapes, ("int8", "int8", "int32"))
    ):
        raise ValueError("unexpected CRT buffer ABI")
    x, b, y = buffers
    ib = tir.ir_builder.create()
    image, weights, result = map(ib.buffer_ptr, buffers)
    a = work.attributes
    if not g.dense:
        _, ih, iw, c = shapes[0]
        _, oh, ow, _ = shapes[2]
        sy, sx = a["strides"]
        dy, dx = a["dilation"]
        top, left, _, _ = a["padding"]
        layout = a["kernel_layout"]
    channels = 1 if g.depthwise else g.channels

    def taps(row, out, emit):
        """Visit only one input channel for each depthwise output channel."""
        if g.dense:
            emit(0, 0, 0, 0, 0, 0, None)
            return
        batch = row // (oh * ow)
        with ib.for_range(0, g.kh, name="ry") as ry:
            with ib.for_range(0, g.kw, name="rx") as rx:
                iy = row // ow % oh * sy + ry * dy - top
                ix = row % ow * sx + rx * dx - left
                valid = tir.all(iy >= 0, iy < ih, ix >= 0, ix < iw)
                emit(ry, rx, batch, iy, ix, (ry * g.kw + rx) * channels, valid)

    def products(index, ptr, start, out, weight_offset, span):
        with ib.for_range(0, span // tile, name="block") as block:
            base = block * tile
            result[index] = tir.call_extern(
                "int32",
                dot.symbol,
                ptr.access_ptr("r", offset=start + base),
                b.access_ptr("r", offset=out * g.stride + weight_offset + base),
                result[index],
            )

    def gather(row, out, patch, prefix):
        def write(ry, rx, batch, iy, ix, base, valid):
            with ib.for_range(0, channels, name="ch") as ch:
                if g.dense:
                    value = image[row, ch]
                else:
                    ic = out // g.depthwise if g.depthwise else ch
                    # if_then_else is lazy even for asymmetric border padding.
                    value = tir.if_then_else(valid, image[batch, iy, ix, ic], tir.const(0, "int8"))
                patch[prefix + base + ch] = value

        taps(row, out, write)
        if g.stride > g.reduction:
            with ib.for_range(0, g.stride - g.reduction, name="tail") as pos:
                patch[prefix + g.reduction + pos] = tir.const(0, "int8")

    def direct(row, out, index):
        def update(ry, rx, batch, iy, ix, base, valid):
            if dot:
                pos = row * g.channels if g.dense else ((batch * ih + iy) * iw + ix) * c
                products(index, x, pos, out, base, g.channels)
                return
            with ib.for_range(0, channels, name="ch") as ch:
                if g.dense:
                    left_value = image[row, ch]
                    right_value = weights[out, ch]
                else:
                    ic = out // g.depthwise if g.depthwise else ch
                    left_value = image[batch, iy, ix, ic]
                    split = g.depthwise and work.inputs[1].shape[layout.index("I")] != 1
                    axes = {
                        "H": ry,
                        "W": rx,
                        "O": ic if split else out,
                        "I": out % g.depthwise if split else ch,
                    }
                    right_value = weights[tuple(axes[d] for d in layout)]
                result[index] = result[index] + left_value.astype("int32") * right_value.astype(
                    "int32"
                )

        def guarded(ry, rx, batch, iy, ix, base, valid):
            with ib.if_scope(valid):
                update(ry, rx, batch, iy, ix, base, valid)

        taps(row, out, update if g.dense else guarded)

    with ib.for_range(0, g.rows, name="row", kind="parallel" if spec.launch else "serial") as row:
        if g.private:
            # For CPU C only a constant-size "global" allocation below the
            # stack threshold is lowered to a C array. Its lexical position
            # inside the parallel body gives each worker a separate lifetime.
            patch = ib.allocate("int8", g.private, name="patch", scope="global")
            prefix = ib.let(
                "offset",
                tir.call_pure_extern(
                    "int32", "flex_crt_prefix16", patch.asobject().access_ptr("r")
                ),
            )
            if not g.depthwise:
                gather(row, None, patch, prefix)
        with ib.for_range(0, g.outputs, name="oc") as out:
            index = (row, out) if g.dense else (row // (oh * ow), row // ow % oh, row % ow, out)
            result[index] = tir.const(0, "int32")
            if g.private:
                if g.depthwise:
                    gather(row, out, patch, prefix)
                if dot:
                    products(index, patch.asobject(), prefix, out, 0, g.stride)
                else:
                    with ib.for_range(0, g.stride, name="k") as k:
                        result[index] = result[index] + patch[prefix + k].astype("int32") * weights[
                            out, k
                        ].astype("int32")
            else:
                direct(row, out, index)
    body = ib.get()
    if spec.launch:
        if not isinstance(body, tir.For) or body.kind != tir.ForKind.PARALLEL:
            raise ValueError("expected one outer CRT parallel region")
        body = tir.For(
            body.loop_var,
            body.min,
            body.extent,
            body.kind,
            body.body,
            annotations={"tir.parallel_num_tasks": spec.launch},
        )
    payload = (_PREFIX if g.private else "") + (dot.source if dot else "")
    if payload:
        body = tir.AttrStmt(tir.const(0, "int32"), "pragma_import_c", tir.StringImm(payload), body)
    return fn.with_body(body)
