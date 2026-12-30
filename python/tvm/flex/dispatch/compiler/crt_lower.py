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
#ifndef TVM_FLEX_CRT_ALIGN{a}
#define TVM_FLEX_CRT_ALIGN{a}
#include <stdint.h>
static inline int32_t flex_crt_prefix{a}(int8_t* p) {{
  return (int32_t)((0u - (uintptr_t)p) & {mask}u);
}}
#endif
"""

_ACC_PREFIX = """
#ifndef TVM_FLEX_CRT_ACC{a}
#define TVM_FLEX_CRT_ACC{a}
static inline int32_t flex_crt_acc{a}(int32_t* p) {{
  return (int32_t)(((0u - (uintptr_t)p) & {mask}u) >> 2);
}}
#endif
"""


def check_operands(ex, task, call, graph, args):
    """Regenerate the packed constant when installing the chosen implementation."""
    work = ex.assessment.report.workloads[call.workload_id]
    spec, g, _ = validate(ex.assessment.resolution, ex.study.snapshot.resources, task, work)
    if work.quantization:
        _check_qnn(ex, task, call, graph, args, spec)
        return
    if len(args) != 2 or type(args[0]) is not int or args[0] != 0:
        raise ValueError("unexpected CRT data binding")
    if not g.packing:
        valid = type(args[1]) is int and args[1] == 1
    else:
        expected = packed(work, g, graph.arrays[call.arguments[1].source])
        valid = isinstance(args[1], relay.Constant) and tvm.ir.structural_equal(args[1], expected)
    if not valid:
        raise ValueError("stale CRT weight bytes")


def _check_qnn(ex, task, call, graph, args, spec):
    """Regenerate the packed row, compensation, bias and all fixed-point operands at replay."""
    from .choices import Implementation
    from .extraction import _infer_one
    from .fusion import compose
    from .materialize import primitive

    nodes = {
        edge.source: node
        for node, edge in graph.refs.items()
        if isinstance(node, relay.Call) and hasattr(edge, "source")
    }
    occurrences = ex.assessment.report.occurrences
    fused = task.options.get("fusion")
    start = next(i for i, v in enumerate(occurrences) if v.id == call.id)
    members = occurrences[start : start + (3 if fused else 1)]
    calls = [nodes[v.id] for v in members]
    parts = []
    with ex.target, tvm.transform.PassContext(opt_level=0, config=dict(ex.config)):
        for i, (v, node) in enumerate(zip(members, calls)):
            impl = Implementation(crt=spec, qnn="direct") if i == 0 else Implementation()
            part = primitive(
                node, v, ex.assessment, graph, {}, impl, ex.target, ex.runtime, ex.config
            )
            parts.append(_infer_one(part))
        expected = (compose(parts, calls, fused) if fused else parts[0]).arguments
    if len(args) != len(expected) or any(
        (type(a) is not int or a != b)
        if isinstance(b, int)
        else (not isinstance(a, relay.Constant) or not tvm.ir.structural_equal(a, b))
        for a, b in zip(args, expected)
    ):
        raise ValueError("stale CRT QNN operands")


def _finish(original, work, fused, rewrite=None):
    from .epilogue import pointwise_store

    sch = tir.Schedule(original)
    blocks = list(sch.get_child_blocks(sch.get_block("root")))
    matches = [
        i for i, block in enumerate(blocks) if sch.get(block).name_hint.startswith("flex_qnn_")
    ]
    if len(matches) != 1:
        raise ValueError("expected one direct QNN reduction")
    tail = blocks[matches[0] :]
    if not fused and len(tail) == 1:
        return None
    return pointwise_store(
        sch, tail, len(work.outputs[0].shape), "int8" if fused else "int32", rewrite=rewrite
    )


def rescale(original, work, spec, fusion, args):
    """Derive both the lowering and its task identity from the same checked code."""
    from .requantize import HighWord

    proof = None
    if fusion and spec.requantize != "reference":
        proof = HighWord(original["main"], args, work, fusion["double_rounding"])
        if spec.lane_epilogue:
            finish = _finish(original, work, True)
            parameters = proof.position_parameters(finish, len(work.outputs[0].shape))
            return parameters, proof.mode
    return _finish(original, work, bool(fusion), proof), proof.mode if proof else None


def _replay_finish(ex, task, original, work, spec):
    fusion = task.options.get("fusion")
    if not fusion:
        if "q31" in task.options or spec.lane_epilogue:
            raise ValueError("unexpected requantization on an unfused contraction")
        return _finish(original, work, False) if work.quantization else None
    finish = None
    # A fixed graph may combine sites from different extraction columns.
    # Check every use in this graph, with its own immutable operands.
    uses = (
        (v.id, step.calls[0]) for v in ex.study.variants for step in v.steps if step.task == task.id
    )
    for key in uses:
        primitive = ex._primitives[key]
        finish, mode = rescale(original, work, spec, fusion, primitive.arguments)
        if task.options.get("q31") != mode:
            raise ValueError("stale CRT requantization policy")
    if finish is None:
        raise ValueError("missing fused CRT operands")
    return finish


def _check_input(ex, task, original):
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


def lower(ex, task, original):
    _check_input(ex, task, original)
    if "crt_residual" in task.options:
        from .residual import lower as lower_residual

        return lower_residual(ex, task, original)
    work = ex.assessment.report.workloads[task.bindings[0].workload]
    state = ex.assessment.resolution
    spec, g, entry = validate(state, ex.study.snapshot.resources, task, work)
    dot = artifact(state, entry.id) if entry else None
    tile = entry.instruction.op.k if entry else None
    finish = _replay_finish(ex, task, original, work, spec)
    fresh = entry is not None and entry.instruction.op.reduction == "initialize"
    fn = _program(original["main"], work, spec, g, dot, tile, finish=finish, fresh=fresh)
    return tvm.IRModule({"main": fn})


def _program(fn, work, spec, g, dot, tile, *, finish=None, fresh=False):
    buffers = [fn.buffer_map[v] for v in fn.params]
    w_shape = g.weight_shape if g.packing else work.inputs[1].shape
    shapes = (work.inputs[0].shape, w_shape, work.outputs[0].shape)
    output = buffers[-1].dtype if finish else "int32"
    data = buffers[:2] + buffers[-1:]
    if (not work.quantization and len(buffers) != 3) or any(
        b.strides or tuple(map(int, b.shape)) != shape or b.dtype != dtype
        for b, shape, dtype in zip(data, shapes, ("int8", "int8", output))
    ):
        raise ValueError("unexpected CRT buffer ABI")
    x, b, _ = data
    ib = tir.ir_builder.create()
    image, weights, result = map(ib.buffer_ptr, data)
    pad = work.quantization[0].zero_point[0] if work.quantization else 0
    a = work.attributes
    if not g.dense:
        _, ih, iw, c = shapes[0]
        _, oh, ow, _ = shapes[2]
        sy, sx = a["strides"]
        dy, dx = a["dilation"]
        top, left, _, _ = a["padding"]
        layout = a["kernel_layout"]
    channels = 1 if g.depthwise else g.channels

    def position(row, ry, rx):
        batch = row // (oh * ow)
        iy = row // ow % oh * sy + ry * dy - top
        ix = row % ow * sx + rx * dx - left
        valid = tir.all(iy >= 0, iy < ih, ix >= 0, ix < iw)
        return batch, iy, ix, valid

    def taps(row, out, emit):
        """Visit only one input channel for each depthwise output channel."""
        if g.dense:
            emit(0, 0, 0, 0, 0, 0, None)
            return
        with ib.for_range(0, g.kh, name="ry") as ry:
            with ib.for_range(0, g.kw, name="rx") as rx:
                batch, iy, ix, valid = position(row, ry, rx)
                emit(ry, rx, batch, iy, ix, (ry * g.kw + rx) * channels, valid)

    def products(accumulator, index, ptr, start, out, weight_offset, span):
        with ib.for_range(0, span // tile, name="block") as block:
            base = block * tile
            accumulator[index] = tir.call_extern(
                "int32",
                dot.symbol,
                ptr.access_ptr("r", offset=start + base),
                b.access_ptr("r", offset=out * g.stride + weight_offset + base),
                accumulator[index],
            )

    def gather(row, out, patch, prefix, lane=None):
        def write(ry, rx, batch, iy, ix, base, valid):
            with ib.for_range(0, channels, name="ch") as ch:
                if g.dense:
                    value = image[row, ch]
                else:
                    ic = out // g.depthwise if g.depthwise else ch
                    # if_then_else is lazy even for asymmetric border padding.
                    value = tir.if_then_else(
                        valid, image[batch, iy, ix, ic], tir.const(pad, "int8")
                    )
                index = base + ch
                if lane is not None:
                    if g.rows % g.width:
                        value = tir.if_then_else(row < g.rows, value, tir.const(pad, "int8"))
                    index = index * g.width + lane
                patch[prefix + index] = value

        taps(row, out, write)
        if g.stride > g.reduction:
            with ib.for_range(0, g.stride - g.reduction, name="tail") as pos:
                patch[prefix + g.reduction + pos] = tir.const(0, "int8")

    def direct(row, out, accumulator, index):
        def update(ry, rx, batch, iy, ix, base, valid, border=False):
            if dot and not border:
                pos = row * g.channels if g.dense else ((batch * ih + iy) * iw + ix) * c
                products(accumulator, index, x, pos, out, base, g.channels)
                return
            with ib.for_range(0, channels, name="ch") as ch:
                if g.dense:
                    left_value = image[row, ch]
                    right_value = weights[out, ch]
                else:
                    ic = out // g.depthwise if g.depthwise else ch
                    left_value = tir.const(pad, "int8") if border else image[batch, iy, ix, ic]
                    split = g.depthwise and work.inputs[1].shape[layout.index("I")] != 1
                    axes = {
                        "H": ry,
                        "W": rx,
                        "O": ic if split else out,
                        "I": out % g.depthwise if split else ch,
                    }
                    right_value = (
                        weights[out, base + ch]
                        if g.packing
                        else weights[tuple(axes[d] for d in layout)]
                    )
                accumulator[index] = accumulator[index] + left_value.astype(
                    "int32"
                ) * right_value.astype("int32")

        def guarded(ry, rx, batch, iy, ix, base, valid):
            with ib.if_scope(valid):
                update(ry, rx, batch, iy, ix, base, valid)
            if pad and any(a["padding"]):
                with ib.else_scope():
                    update(ry, rx, batch, iy, ix, base, valid, border=True)

        taps(row, out, update if g.dense else guarded)

    def scalar_row(row):
        if g.private:
            # For CPU C only a constant-size "global" allocation below the
            # stack threshold is lowered to a C array. Its lexical position
            # inside the parallel body gives each worker a separate lifetime.
            patch = ib.allocate("int8", g.private, name="patch", scope="global")
            prefix = ib.let(
                "offset",
                tir.call_pure_extern(
                    "int32", f"flex_crt_prefix{g.alignment}", patch.asobject().access_ptr("r")
                ),
            )
            if not g.depthwise:
                gather(row, None, patch, prefix)
        with ib.for_range(0, g.outputs, name="oc") as out:
            index = (row, out) if g.dense else (row // (oh * ow), row // ow % oh, row % ow, out)
            dest = index
            accumulator = result
            if finish:
                accumulator = ib.allocate("int32", 1, name="acc", scope="global")
                index = 0
            accumulator[index] = tir.const(0, "int32")
            if g.private:
                if g.depthwise:
                    gather(row, out, patch, prefix)
                if dot:
                    products(accumulator, index, patch.asobject(), prefix, out, 0, g.stride)
                else:
                    with ib.for_range(0, g.stride, name="k") as k:
                        accumulator[index] = accumulator[index] + patch[prefix + k].astype(
                            "int32"
                        ) * weights[out, k].astype("int32")
            else:
                direct(row, out, accumulator, index)
            if finish:
                result[dest] = finish(accumulator[index], dest)

    def pack_panel(group, panel, prefix):
        stage = g.gather

        # A negative offset selects the constant pad row. Compute each
        # position separately so a group can cross rows and batch boundaries.
        def pack_group(ry, rx, _batch, _iy, _ix, base, _valid):
            with ib.for_range(0, channels // stage.columns, name="chunk") as chunk:
                with ib.for_range(0, g.width // stage.rows, name="half") as half:
                    first = group * g.width + half * stage.rows
                    offsets = []
                    for lane in range(stage.rows):
                        row = first + lane
                        valid = row < g.rows
                        if g.dense:
                            source = row * channels
                        else:
                            batch, iy, ix, inside = position(row, ry, rx)
                            valid = tir.all(valid, inside)
                            source = ((batch * ih + iy) * iw + ix) * channels
                        offsets.append(tir.if_then_else(valid, source + chunk * stage.columns, -1))
                    start = prefix + (base + chunk * stage.columns) * g.width + half * stage.rows
                    ib.emit(
                        tir.call_extern(
                            "void",
                            stage.function(pad),
                            x.access_ptr("r"),
                            panel.asobject().access_ptr("w", offset=start),
                            *offsets,
                        )
                    )

        taps(group * g.width, None, pack_group)

    def broadcast_tile(group):
        """Broadcast either the input at one position or the weight for one channel."""
        channel_lanes = g.lanes == "channels"
        if spec.method == "local":
            panel = ib.allocate("int8", g.panel_bytes, name="panel", scope="global")
            prefix = ib.let(
                "offset",
                tir.call_pure_extern(
                    "int32", f"flex_crt_prefix{g.alignment}", panel.asobject().access_ptr("r")
                ),
            )
            if channel_lanes:
                gather(group, None, panel, prefix)
            elif g.gather:
                pack_panel(group, panel, prefix)
            else:
                with ib.for_range(0, g.width, name="position") as p:
                    gather(group * g.width + p, None, panel, prefix, p)
            lhs = panel.asobject().access_ptr("r", offset=prefix)
        else:
            # Only dense and unpadded 1x1 channel tiles have a contiguous input vector.
            if g.dense:
                offset = group * g.channels
            else:
                y = group // (oh * ow) * ih + group // ow % oh * sy
                offset = (y * iw + group % ow * sx) * c
            lhs = x.access_ptr("r", offset=offset)
        acc = ib.allocate("int32", g.accumulator_words, name="acc", scope="global")
        base = ib.let(
            "acc_base",
            tir.call_pure_extern(
                "int32", f"flex_crt_acc{g.alignment}", acc.asobject().access_ptr("r")
            ),
        )
        if g.output_tile:
            slab = ib.allocate("int8", g.output_tile, name="slab", scope="global").asobject()
            start = ib.let(
                "slab_offset",
                tir.call_pure_extern(
                    "int32", f"flex_crt_prefix{g.alignment}", slab.access_ptr("r")
                ),
            )
        width = g.width if channel_lanes else 1
        with ib.for_range(0, g.outputs // width, name="oc") as oc:
            if not fresh:
                with ib.for_range(0, g.width, name="zero") as i:
                    acc[base + i] = tir.const(0, "int32")
            rhs = b.access_ptr("r", offset=oc * width * g.reduction)
            dst = acc.asobject().access_ptr("w" if fresh else "rw", offset=base)
            ib.emit(tir.call_extern("void", dot.symbol, lhs, rhs, dst))
            if g.epilogue:
                stage = g.epilogue
                columns = stage.columns
                output = group * g.width * g.outputs + oc
                if g.output_tile:
                    block = slab.access_ptr("w", offset=start + oc % columns * g.width)
                    ib.emit(
                        tir.call_extern(
                            "void",
                            stage.symbol,
                            acc.asobject().access_ptr("rw", offset=base),
                            block,
                            *finish(oc),
                        )
                    )
                    with ib.if_scope(oc % columns == columns - 1):
                        ib.emit(
                            tir.call_extern(
                                "void",
                                stage.scatter,
                                slab.access_ptr("r", offset=start),
                                data[-1].access_ptr("w", offset=output - (columns - 1)),
                                g.outputs,
                            )
                        )
                else:
                    ib.emit(
                        tir.call_extern(
                            "void",
                            stage.symbol,
                            acc.asobject().access_ptr("r", offset=base),
                            data[-1].access_ptr("w", offset=output),
                            g.outputs,
                            *finish(oc),
                        )
                    )
                return
            with ib.for_range(0, g.width, name="lane") as lane:
                row = group if channel_lanes else group * g.width + lane
                out = oc * g.width + lane if channel_lanes else oc
                dest = (row, out) if g.dense else (row // (oh * ow), row // ow % oh, row % ow, out)
                value = acc[base + lane]
                if finish:
                    value = finish(value, dest)
                if not channel_lanes and g.rows % g.width:
                    with ib.if_scope(row < g.rows):
                        result[dest] = value
                else:
                    result[dest] = value

    kind = "parallel" if spec.launch else "serial"
    with ib.for_range(0, g.iterations, name="row", kind=kind) as row:
        if g.lanes:
            broadcast_tile(row)
        else:
            scalar_row(row)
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
    return fn.with_body(_imports(body, g, pad, dot))


def _imports(body, g, pad, dot):
    # Resolve only the transformations selected in the physical plan.
    transforms = []
    if g.gather or g.epilogue:
        from ...intrin.library import helper

        definitions = [helper(stage, pad) for stage in (g.gather, g.epilogue) if stage]
        transforms = list(dict.fromkeys(common for common, _ in definitions))
        transforms.extend(source for _, source in definitions)
    payload = (
        (_PREFIX.format(a=g.alignment, mask=g.alignment - 1) if g.private else "")
        + (_ACC_PREFIX.format(a=g.alignment, mask=g.alignment - 1) if g.lanes else "")
        + "".join(transforms)
        + (dot.source if dot else "")
    )
    if payload:
        body = tir.AttrStmt(tir.const(0, "int32"), "pragma_import_c", tir.StringImm(payload), body)
    return body
