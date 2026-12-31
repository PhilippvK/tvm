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

"""Opt-in fixed native panels over signed spatial patches.

The physical operands are the same ones described by the scalar patch
implementation. The direct dense/pointwise matcher is never relaxed.
"""

from dataclasses import replace
from math import prod
from typing import Mapping

from tvm import ir, relay, tir

from ...intrin.match import target_checks
from ...intrin.native import RegisterPanel, panel_for
from ...target.execution import GroupResolution
from ..layouts import conv_geometry
from .choices import Alternative, Implementation
from .parallel import group_plan
from .spatial import Im2Col, PatchPanel, zero_point


# Version the measured lowering separately from the operand/ISA contract.
# Full-K fixed panels already used these loops. Fixed updates and native
# schedules previously decomposed a flat reduction index for every byte.
GATHER_VERSION = "spatial-loops-v1"


def direct_view(work, k):
    """Can each row read its exact K bytes directly from this physical image?"""
    attrs = work.attributes
    return (
        attrs["data_layout"] == "NHWC"
        and prod(attrs["kernel_size"]) == 1
        and not any(attrs["padding"])
        and tuple(attrs["strides"]) == (1, 1)
        and work.inputs[0].shape[-1] == k
    )


def fixed_gather(entry, work, spec):
    """Only materialized fixed updates changed code alongside the native schedules."""
    if not entry.is_panel and not direct_view(work, spec.storage(work)[0][1]):
        return GATHER_VERSION
    return None


def requests(source, entries, deployment, tune):
    """Keep deployment assignments independent of any MetaSchedule history."""
    if entries is None:
        return {}
    if not isinstance(entries, Mapping) or not entries or deployment is None or tune:
        raise ValueError("patch_panels requires fixed CPU deployment and a nonempty call map")
    for call, item in entries.items():
        if call not in source.preserved or not isinstance(item, PatchPanel):
            raise ValueError(f"expected a preserved source call and PatchPanel for {call}")
    return dict(entries)


def _entry(resolution, key):
    if not isinstance(resolution, GroupResolution):
        raise ValueError("native patches require a verified group")
    try:
        entry = resolution.profile.catalog.get(key)
    except (KeyError, StopIteration) as err:
        raise ValueError(f"unknown panel {key}") from err
    if (
        not entry.native
        or entry.family not in resolution.requested
        or (entry.is_panel and entry.options.row_group != 1)
    ):
        raise ValueError("expected an enabled native single-group panel")
    errors = list(target_checks(entry, resolution))
    if errors:
        raise ValueError(f"unavailable panel {key}: {errors[0].code}")
    if entry.is_panel:
        return entry, panel_for(entry)
    # The update advances by op.k. Preserve the declared full-span bounds
    # and keep the import symbol separate from its optional object dependency.
    op = entry.instruction.op
    shape = (op.m, op.n, op.k)
    blocking = tuple(d // unit for d, unit in zip(shape, entry.native.tile))
    return entry, RegisterPanel(
        *shape, 1, blocking, None, None, entry.leaf.minimum, entry.leaf.maximum
    )


def implementation(resolution, resources, request, cpus):
    entry, p = _entry(resolution, request.kernel)
    if not entry.is_panel and request.mode != "local":
        raise ValueError("native updates require local patches")
    threads = group_plan(resolution, resources, request.kernel, cpus).threads
    local = request.mode == "local"
    spec = Im2Col(
        request.mode, p.m if local else 0, request.order, p.step, p.n, threads if local else 1
    )
    return Alternative("default", (Implementation(layout=request.layout, im2col=spec),))


def resolve_columns(state, resources, specs):
    """Expand placement-dependent gather geometry before primitive extraction.

    The same Relay compute may serve several physical kernels. Keep the
    binding per column and call so it cannot leak into a scalar control.
    """
    bindings = {}
    ((region, choices),) = specs
    result = []
    default = next(c for c in choices if c.control == "default")
    for option in choices:
        if option.id == "base" and option.implementations == default.implementations:
            # Both would lower to exactly the same fixed scalar functions.
            continue
        items = []
        for name, impl in zip(region.calls, option.implementations):
            if impl.patch:
                bindings[option.id, name] = (impl.patch, impl.cpu_ids)
                (physical,) = implementation(
                    state, resources, impl.patch, impl.cpu_ids
                ).implementations
                impl = replace(physical, fuse=impl.fuse)
            items.append(impl)
        result.append(replace(option, implementations=tuple(items)))
    return [(region, tuple(result))], bindings


def scratch(work, spec, p, *, fused=False):
    shared, private = spec.scratch(work)
    if p.pack_symbol:
        private += p.m * spec.storage(work)[0][1]
    if fused:
        private += 4 * p.m * work.outputs[0].shape[-1]
    return shared, private


def validate(resolution, task, work):
    """Check the patch ABI independently of the direct-kernel inventory."""
    ref = task.kernel
    entry, p = _entry(resolution, ref.id)
    spec = Im2Col(**task.options["im2col"])
    if (
        task.use_meta_schedule
        or task.schedule != "fixed"
        or task.packing != "im2col"
        or entry.digest != ref.digest
        or entry.implementation.provider != ref.provider
        or entry.family != task.execution.family
        or (spec.n_block, spec.k_block) != (p.n, p.step)
        or (not entry.is_panel and spec.mode != "local")
        or (spec.mode == "local" and (spec.rows != p.m or spec.workers != task.execution.threads))
    ):
        raise ValueError("invalid patch task, CPU group or ABI")
    if (
        work.op != "conv2d"
        or conv_geometry(work).connectivity != "ordinary"
        or tuple(x.dtype for x in (work.inputs[0], work.inputs[1], work.outputs[0]))
        != ("int8", "int8", "int32")
    ):
        raise ValueError("expected ordinary signed INT8 convolution")
    if task.options.get("patch_gather") != fixed_gather(entry, work, spec):
        raise ValueError("stale fixed patch gather")
    attr = work.attributes
    zero = zero_point(work)
    if (
        not -128 <= zero <= 127
        or attr["data_layout"] not in ("NHWC", "NCHW")
        or attr["out_layout"] != "NHWC"
    ):
        raise ValueError("invalid spatial layout or padding value")
    (m, k), _ = spec.storage(work)
    n = work.outputs[0].shape[-1]
    if not p.fits(m, n, k) or (m // p.m) % task.execution.threads:
        raise ValueError("patches require full panels and balanced worker tiles")
    fused = "fusion" in task.options
    if fused and (
        not entry.is_panel
        or spec.mode != "local"
        or attr["data_layout"] != "NHWC"
        or not task.options.get("tir.tflite_double_rounding")
        or len(task.bindings) != 3
        or task.options["fusion"].get("kind") != "bias_requantize"
    ):
        raise ValueError("invalid fused patch contract")
    if (task.scratch_bytes, task.private_bytes) != scratch(work, spec, p, fused=fused):
        raise ValueError("stale patch scratch")
    if k * 128 * (128 + abs(zero)) > 2 ** 31 - 1:
        raise ValueError("cannot prove signed int32 accumulation")
    return p, spec


def validate_operands(task, work, arrays, call, args):
    """Regenerate both physical B and the activation zero-point correction."""
    from .im2col import packed

    spec = Im2Col(**task.options["im2col"])
    expected = packed(work, arrays[call.arguments[1].source], spec, zero_point(work))
    if (
        len(args) != 3
        or type(args[0]) is not int
        or args[0] != 0
        or any(
            not isinstance(value, relay.Constant) or not ir.structural_equal(value, reference)
            for value, reference in zip(args[1:], expected)
        )
    ):
        raise ValueError(f"stale patch operands for {call.id}")


def lower(ex, task, original, cpus):
    from ..layouts import physical_workload

    report = ex.assessment.report
    work = report.workloads[task.bindings[0].workload]
    if task.layout:
        work = physical_workload(work, task.layout)
    p, spec = validate(ex.assessment.resolution, task, work)
    if (
        task.scratch_bytes + task.private_bytes * len(cpus)
        > ex.study.snapshot.resources.scratch_bytes
    ):
        raise ValueError("insufficient scratch for gathered patches")
    if not ex.assessment.resolution.profile.catalog.get(task.kernel.id).is_panel:
        from .convolution_lower import fixed_update
        from .convolution_plan import cpu_region

        return fixed_update(ex, cpu_region(ex.assessment.resolution, task, work, p, spec, None))
    finish = None
    if "fusion" in task.options:
        from .epilogue import panel_finish

        finish = panel_finish(original)
    return ir.IRModule({"main": program(original["main"], work, p, spec, cpus, finish=finish)})


def emit_patch(ib, work, spec, x, dst, start, count):
    """Emit the declared tap/channel order before any optional leaf-specific packing.

    Local buffers start at zero for every position group. Global storage
    includes earlier rows. Only the image boundary uses the activation
    zero point. Lanes beyond the logical reduction are always zero.
    """
    (_, k), _ = spec.storage(work)
    image = ib.buffer_ptr(x)
    local = spec.mode == "local"
    attrs = work.attributes
    _, oh, ow, _ = work.outputs[0].shape
    hwc = attrs["data_layout"] == "NHWC"
    shape = work.inputs[0].shape
    _, ih, iw, c = shape if hwc else (shape[0], *shape[2:], shape[1])
    top, left, _, _ = attrs["padding"]
    sy, sx = attrs["strides"]
    dy, dx = attrs["dilation"]
    kh, kw = attrs["kernel_size"]
    pad = tir.const(zero_point(work), "int8")
    with ib.for_range(0, count, name="patch_row") as ii:
        row = start + ii
        batch = row // (oh * ow)
        ty = row // ow % oh * sy - top
        tx = row % ow * sx - left

        def emit(ry, rx, ch, j):
            iy = ty + ry * dy
            ix = tx + rx * dx
            item = image[batch, iy, ix, ch] if hwc else image[batch, ch, iy, ix]
            if any(attrs["padding"]):
                # An invalid border access must not be evaluated eagerly.
                item = tir.if_then_else(tir.all(iy >= 0, iy < ih, ix >= 0, ix < iw), item, pad)
            dst[(ii if local else row) * k + j] = item

        if spec.order == "HWI":
            with ib.for_range(0, kh, name="ry") as ry:
                with ib.for_range(0, kw, name="rx") as rx:
                    with ib.for_range(0, c, name="channel") as ch:
                        emit(ry, rx, ch, (ry * kw + rx) * c + ch)
        else:
            with ib.for_range(0, c, name="channel") as ch:
                with ib.for_range(0, kh, name="ry") as ry:
                    with ib.for_range(0, kw, name="rx") as rx:
                        emit(ry, rx, ch, (ch * kh + ry) * kw + rx)
        if k > kh * kw * c:
            with ib.for_range(0, k - kh * kw * c, name="tail") as j:
                dst[(ii if local else row) * k + kh * kw * c + j] = tir.const(0, "int8")


def emit_epilogue(ib, work, rows, base, tile, correction, y, finish):
    """Apply the extracted expression to a completed panel before its only INT8 store."""
    _, oh, ow, n = work.outputs[0].shape
    offset, result = map(ib.buffer_ptr, (correction, y))
    with ib.for_range(0, rows, name="row") as row:
        pos = base + row
        with ib.for_range(0, n, name="out_c") as ch:
            index = (pos // (oh * ow), pos // ow % oh, pos % ow, ch)
            result[index] = finish(tile[row * n + ch] + offset[ch], index)


def program(func, work, p, spec, cpus, *, finish=None):
    """Emit the full-K panel, optionally consuming its tile before the final INT8 store."""
    buffers = [func.buffer_map[v] for v in func.params]
    if finish is None and len(buffers) != 4:
        raise ValueError("unexpected patch arity")
    x, b, correction, *_, y = buffers
    (m, k), weight = spec.storage(work)
    n = work.outputs[0].shape[-1]
    shapes = (work.inputs[0].shape, weight, (n,), work.outputs[0].shape)
    if any(
        buf.strides or tuple(map(int, buf.shape)) != shape or buf.dtype != dtype
        for buf, shape, dtype in zip(
            (x, b, correction, y), shapes, ("int8", "int8", "int32", "int8" if finish else "int32")
        )
    ):
        raise ValueError("unexpected patch buffers")
    _, oh, ow, _ = shapes[-1]
    workers = len(cpus)
    span = p.m * k
    tiles = m // p.m // workers
    ib = tir.ir_builder.create()
    offset, result = map(ib.buffer_ptr, (correction, y))

    local = spec.mode == "local"
    if not local:
        patch = ib.allocate("int8", m * k, name="patch", scope="global")
        with ib.for_range(0, workers, name="prep", kind="parallel") as tid:
            with ib.for_range(0, tiles, name="block") as block:
                row = (tid * tiles + block) * p.m
                emit_patch(ib, work, spec, x, patch, row, p.m)

    with ib.for_range(0, workers, name="worker", kind="parallel") as tid:
        if local:
            patch = ib.allocate("int8", span, name="patch", scope="local")
        if finish:
            accum = ib.allocate("int32", p.m * n, name="accum", scope="local")
        if p.pack_symbol:
            scratch = ib.allocate("int8", span, name="interleaved", scope="local").asobject()
        with ib.for_range(0, tiles, name="block") as block:
            base = (tid * tiles + block) * p.m
            if local:
                emit_patch(ib, work, spec, x, patch, base, p.m)
            lhs = patch.asobject().access_ptr("r", offset=0 if local else base * k)
            length = tir.const(k, "int64")
            if p.pack_symbol:
                ib.emit(
                    tir.call_extern("void", p.pack_symbol, lhs, scratch.access_ptr("w"), length)
                )
                lhs = scratch.access_ptr("r")
            with ib.for_range(0, n // p.n, name="tile") as tile:
                col = tile * p.n
                ib.emit(
                    tir.call_extern(
                        "void",
                        p.symbol,
                        lhs,
                        b.access_ptr("r", offset=col * k),
                        accum.asobject().access_ptr("w", offset=col)
                        if finish
                        else y.access_ptr("w", offset=base * n + col),
                        length,
                        tir.const(n, "int64"),
                    )
                )
            if finish:
                emit_epilogue(ib, work, p.m, base, accum, correction, y, finish)
            elif zero_point(work):
                with ib.for_range(0, p.m, name="row") as row:
                    pos = base + row
                    with ib.for_range(0, n, name="out_c") as ch:
                        index = (pos // (oh * ow), pos // ow % oh, pos % ow, ch)
                        result[index] = result[index] + offset[ch]
    return func.with_body(ib.get()).with_cpu_affinity(cpus)


def build_spatial_candidate(extraction, tasks, *, mod_name="default"):
    """Build a fixed spatial path before timing, without creating observations.

    Map every preserved original call (including casts) to one extracted task ID.
    No unrequested implementation or implied free layout conversion is substituted.
    Measured selection and replay still use select_graph and build.
    """
    from .fixed import build_candidate

    if not extraction.affinity_timing or extraction.tune_panels or not extraction.independent:
        raise ValueError("expected an independent spatial deployment")
    return build_candidate(extraction, tasks, "graph.spatial", mod_name)
