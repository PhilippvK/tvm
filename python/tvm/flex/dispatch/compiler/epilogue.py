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

"""Recognize and lower exclusive, constant-parameter INT8 epilogues on native panels."""
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from tvm import ir, relay, tir
from tvm.meta_schedule.relay_integration import _extract_flex_primitives

from ...workload import Edge
from ..layouts import physical_workload
from ..model import _digest
from .audit import PatchEpilogue
from .choices import Implementation
from .extraction import _ROUNDING, _tir_digest
from . import patch_panel


def _successor(report, producer, operator):
    edge = Edge(producer.id)
    uses = [
        (call, i)
        for call in report.occurrences
        for i, arg in enumerate(call.arguments)
        if arg == edge
    ]
    if edge in report.outputs or len(uses) != 1 or uses[0][1] or uses[0][0].operator != operator:
        raise ValueError(f"{producer.id} requires an exclusive {operator} consumer")
    return uses[0][0]


@dataclass(frozen=True)
class PatchEpilogueOffer:
    """One assessed implementation. An empty reason denotes an admitted task."""

    call: str
    implementation: Implementation
    covered: Tuple[str, ...] = ()
    reason: str = ""
    task: Optional[str] = None


def _chain(report, conv, impl, graph, config):
    from .fusion import policy, _check_bound

    if not config.get(_ROUNDING) or not report.tflite_double_rounding:
        raise ValueError("patch epilogue requires TFLite double rounding")
    if conv.operator != "qnn.conv2d":
        raise ValueError("expected a signed QNN convolution")
    bias = _successor(report, conv, "nn.bias_add")
    req = _successor(report, bias, "qnn.requantize")
    chain = (conv, bias, req)
    q = report.workloads[req.workload_id]
    axis = report.workloads[conv.workload_id].attributes["out_layout"].index("C")
    if not q.quantization or q.quantization[0].axis != axis or not q.inputs[1].shape:
        raise ValueError("expected per-axis requantization on the output channel axis")
    info = policy(report, chain, impl.patch.layout)
    _check_bound(report, chain, graph.arrays[bias.arguments[1 - info["bias_data"]].source])
    return chain


def _panel(assessment, resources, conv, impl):
    state = assessment.resolution
    entry, p = patch_panel._entry(state, impl.patch.kernel)
    work = assessment.report.workloads[conv.workload_id]
    if impl.patch.layout:
        work = physical_workload(work, impl.patch.layout)
    if not entry.is_panel:
        raise ValueError("patch epilogue requires a full reduction")
    if (
        impl.patch.mode != "local"
        or work.attributes["data_layout"] != "NHWC"
        or work.attributes["out_layout"] != "NHWC"
    ):
        raise ValueError("patch epilogue requires a local NHWC panel")
    (physical,) = patch_panel.implementation(
        state, resources, impl.patch, impl.cpu_ids
    ).implementations
    spec = physical.im2col
    (m, k), _ = spec.storage(work)
    if not p.fits(m, work.outputs[0].shape[-1], k) or (m // p.m) % spec.workers:
        raise ValueError("patches require full panels and balanced worker tiles")
    shared, private = patch_panel.scratch(work, spec, p, fused=True)
    if shared + private * spec.workers > resources.scratch_bytes:
        raise ValueError("insufficient scratch for the private INT32 epilogue tile")


def expand(assessment, resources, specs, source, graph, config, discover):
    """Offer fused siblings in linear-sized columns without selecting a graph policy."""
    ((region, columns),) = specs
    if not discover and not any(i.fuse for c in columns for i in c.implementations):
        return specs, {}
    calls = {c.id: c for c in assessment.report.occurrences}
    names = {live: name for name, live in source.preserved.items()}
    explicit = {
        (name, i.to_json())
        for c in columns
        for name, i in zip(region.calls, c.implementations)
        if i.fuse
    }
    offers = {}
    variants = list(columns)
    for col in columns:
        choices = []
        for name, impl in zip(region.calls, col.implementations):
            choices.append(Implementation())
            if not impl.patch or not (impl.fuse or discover):
                continue
            fused = replace(impl, fuse="bias_requantize")
            if not impl.fuse and (name, fused.to_json()) in explicit:
                continue
            key = (col.id if impl.fuse else "epilogue." + col.id, name)
            offer = PatchEpilogueOffer(names[name], impl)
            try:
                chain = _chain(assessment.report, calls[name], impl, graph, config)
                offer = replace(offer, covered=tuple(names[c.id] for c in chain))
                _panel(assessment, resources, calls[name], impl)
            except ValueError as err:
                if impl.fuse:
                    raise
                offers[key] = replace(offer, reason=str(err))
            else:
                offers[key] = offer
                if not impl.fuse:
                    choices[-1] = fused
        if any(c.fuse for c in choices):
            variants.append(replace(col, id="epilogue." + col.id, implementations=tuple(choices)))
    return [(region, tuple(variants))], offers


def _compose(ex, chain, values, bindings):
    """Reuse the actual canonicalized Relay programs and their constant operands."""
    first, *rest = chain
    function, args, _, _, _ = bindings[first.id]
    params = list(function.params)
    operands = list(args)
    body = function.body
    for call in rest:
        fn, args, layout, _, use = bindings[call.id]
        if (
            layout
            or use.call in ex.call_cpu_ids
            or not args
            or type(args[0]) is not int
            or args[0] != 0
        ):
            raise ValueError("epilogue requires unpinned elementwise consumers")
        for arg in args[1:]:
            value = values.get(call.arguments[arg]) if isinstance(arg, int) else arg
            if not isinstance(value, relay.Constant):
                raise ValueError("epilogue requires constant bias and quantization parameters")
            operands.append(value)
        body = relay.bind(fn.body, {fn.params[0]: body})
        params.extend(fn.params[1:])
    combined = relay.Function(params, body).with_attr("Primitive", 1)
    typed = relay.transform.InferType()(ir.IRModule.from_expr(combined))["main"]
    (task,) = _extract_flex_primitives([typed], ex.target, ex.config)
    return typed, tuple(operands), task.dispatched[0]


def panel_finish(original):
    """Inline only the pointwise tail. Keep TVM's shift, zero point, clamp and cast."""
    sch = tir.Schedule(original)
    blocks = list(sch.get_child_blocks(sch.get_block("root")))
    if len(blocks) < 4 or sch.get(blocks[1]).name_hint != "flex_patch_conv":
        raise ValueError("unexpected patch reduction")
    return pointwise_store(sch, blocks[1:], 4, "int8", per_axis=True)


def pointwise_store(sch, blocks, rank, dtype, *, per_axis=False, rewrite=None):
    """Splice a scalar dot into the extracted store without reimplementing Q31 arithmetic."""
    (region,) = sch.get(blocks[0]).writes
    for block in blocks[1:-1]:
        sch.compute_inline(block)
    store = sch.get(blocks[-1]).body
    if not isinstance(store, tir.BufferStore) or store.value.dtype != dtype:
        raise ValueError(f"expected a {dtype} epilogue store")
    axes = store.indices
    if len(axes) != rank or any(not isinstance(a, tir.Var) for a in axes):
        raise ValueError("expected pointwise output")
    acc = tir.Var("accumulator", "int32")
    loads = []
    shifts = []
    shift_op = ir.Op.get("tir.q_multiply_shift_per_axis")

    def replace(node):
        if isinstance(node, tir.BufferLoad) and node.buffer.same_as(region.buffer):
            if not ir.structural_equal(node.indices, axes):
                raise ValueError("non-pointwise reduction consumer")
            loads.append(node)
            return acc
        if isinstance(node, tir.Call) and node.op.same_as(shift_op):
            shifts.append(node)
        return None

    value = tir.stmt_functor.ir_transform(store, None, replace).value
    if per_axis and len(shifts) != 1:
        raise ValueError("expected a single per-axis requantization")
    if len(loads) != 1:
        raise ValueError("expected a single pointwise reduction consumer")
    if rewrite is not None:
        value = rewrite(value, acc)

    def finish(tile, index):
        replacements = {a: tir.Cast(a.dtype, i) for a, i in zip(axes, index)}
        replacements[acc] = tile
        return tir.stmt_functor.substitute(value, replacements)

    return finish


def fuse(ex, report, source, values, bindings, programs):
    """Replace one binding and return the live IDs consumed by its epilogue."""
    if type(source) is not str or source not in ex.source.preserved:
        raise ValueError("patch epilogue needs a preserved convolution ID")
    if ex.deployment is None or ex.tune_panels or ex.executor.name != "graph":
        raise ValueError("patch epilogue needs a fixed CPU graph deployment")
    if not ex.config.get(_ROUNDING):
        raise ValueError("patch epilogue requires TFLite double rounding")
    name = ex.source.preserved[source]
    conv = next(c for c in report.occurrences if c.id == name)
    _, _, layout, region, use = bindings[name]
    task = next(t for t in ex.study.tasks if t.id == use.task)
    if conv.operator != "qnn.conv2d" or "im2col" not in task.options:
        raise ValueError("expected a quantized patch convolution")
    work = report.workloads[conv.workload_id]
    if layout:
        work = physical_workload(work, layout)
    panel, spec = patch_panel.validate(ex.assessment.resolution, task, work)
    if not ex.assessment.resolution.profile.catalog.get(task.kernel.id).is_panel:
        raise ValueError("the fixed epilogue requires a full reduction")
    if spec.mode != "local" or work.attributes["data_layout"] != "NHWC":
        raise ValueError("epilogue requires a local NHWC register panel")
    bias = _successor(report, conv, "nn.bias_add")
    req = _successor(report, bias, "qnn.requantize")
    private = 4 * panel.m * work.outputs[0].shape[-1]
    needed = task.scratch_bytes + (task.private_bytes + private) * task.execution.threads
    if needed > ex.study.snapshot.resources.scratch_bytes:
        raise ValueError("insufficient scratch for the private INT32 epilogue tile")

    chain = (conv, bias, req)
    fn, operands, original = _compose(ex, chain, values, bindings)
    scheduled = patch_panel.program(
        original["main"], work, panel, spec, task.execution.cpu_ids, finish=panel_finish(original)
    )
    module = ir.IRModule({"main": scheduled})
    uses = [bindings[c.id][-1] for c in chain]
    code = _digest(
        "patch-epilogue", ([v.code for v in uses], _tir_digest(original), _tir_digest(module))
    )
    programs[code] = [original, module]
    updated = use._replace(code=code, epilogue=PatchEpilogue(uses[1].call, uses[2].call, private))
    fn = fn.with_attr("flex.code", code).with_attr("flex.replay", 1)
    bindings[name] = (fn, operands, layout, region, updated)
    return bias.id, req.id


def validate_tail(ex, assessment, graph, calls, conv, use, args):
    """Match lifted bias and fixed-point constants to the live graph before emitting code."""
    from tvm import transform
    from .materialize import primitive
    from .extraction import _infer_one

    report = assessment.report
    bias = _successor(report, conv, "nn.bias_add")
    req = _successor(report, bias, "qnn.requantize")
    if not use.covered or tuple(ex.source.preserved[c] for c in use.covered) != (
        conv.id,
        bias.id,
        req.id,
    ):
        raise ValueError("stale patch epilogue coverage")
    expected = []
    with ex.target, transform.PassContext(opt_level=0, config=dict(ex.config)):
        for call in (bias, req):
            op = calls[call.id]
            part = primitive(
                op, call, assessment, graph, {}, Implementation(), ex.target, ex.runtime, ex.config
            )
            data, *params = _infer_one(part).arguments
            if type(data) is not int or data != 0:
                raise ValueError("invalid patch epilogue input")
            expected.extend(op.args[p] if isinstance(p, int) else p for p in params)
    if len(args) != len(expected) or not all(
        isinstance(a, relay.Constant) and ir.structural_equal(a, b) for a, b in zip(args, expected)
    ):
        raise ValueError(f"stale patch epilogue operands at {conv.id}")
    return bias.id, req.id
