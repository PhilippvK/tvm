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

"""Cost an exclusive bias and requantize chain as one physical invocation."""

from dataclasses import replace
from math import frexp

import tvm
from tvm import relay

from ...workload import Edge
from .qnn import contract


def _exclusive(report, producer, consumer):
    edge = Edge(producer.id)
    uses = [
        (call.id, i)
        for call in report.occurrences
        for i, arg in enumerate(call.arguments)
        if arg == edge
    ]
    if edge in report.outputs or len(uses) != 1 or uses[0][0] != consumer.id:
        raise ValueError(f"{producer.id} needs an exclusive epilogue consumer")
    return uses[0][1]


def policy(report, sequence, layout):
    """Check original data flow and numerical axes independently of physical lowering."""
    if len(sequence) != 3:
        raise ValueError("bias_requantize needs three consecutive source calls")
    first, bias, req = sequence
    if (
        first.operator not in ("qnn.dense", "qnn.conv2d")
        or bias.operator not in ("nn.bias_add", "add")
        or req.operator != "qnn.requantize"
    ):
        raise ValueError("bias_requantize needs a QNN contraction, bias and qnn.requantize")
    pos = next(i for i, call in enumerate(report.occurrences) if call.id == first.id)
    if tuple(report.occurrences[pos : pos + 3]) != tuple(sequence):
        raise ValueError("bias_requantize needs consecutive calls in source order")
    index = _exclusive(report, first, bias)
    if _exclusive(report, bias, req) != 0:
        raise ValueError("invalid requantize data operand")
    if bias.arguments[1 - index].source not in report.constants:
        raise ValueError("fusion requires a constant bias")
    if any(edge.source not in report.constants for edge in req.arguments[1:]):
        raise ValueError("fusion requires constant requantization parameters")
    source, add, out = (report.workloads[call.workload_id] for call in sequence)
    signed = contract(source, first.weight is not None)
    shape = source.outputs[0].shape
    axis = signed["axis"]
    channels = signed["channels"]
    b = add.inputs[1 - index]
    if bias.operator == "nn.bias_add":
        valid = (
            index == 0 and add.attributes["axis"] % len(shape) == axis and b.shape == (channels,)
        )
    else:
        padded = (1,) * (len(shape) - len(b.shape)) + b.shape
        valid = padded == tuple(channels if i == axis else 1 for i in range(len(shape)))
    if not valid or b.dtype != "int32" or add.outputs[0].shape != shape:
        raise ValueError("fusion requires a per-channel int32 bias")
    if (
        out.inputs[0].dtype != "int32"
        or out.outputs[0].dtype != "int8"
        or out.outputs[0].shape != shape
    ):
        raise ValueError("fusion requires int32 to int8 requantization")
    qa, qo = out.quantization
    if (
        qa.axis not in (None, axis)
        or qo.axis is not None
        or not qa.scale
        or not qo.scale
        or len(qa.scale) not in (1, channels)
        or len(qo.scale) != 1
        or not qa.zero_point
        or any(qa.zero_point)
        or not qo.zero_point
        or len(qo.zero_point) != 1
    ):
        raise ValueError(
            "fusion requires static per-tensor or per-channel accumulator scales and zero-centered int32"
        )
    return dict(
        kind="bias_requantize",
        axis=layout.output.index("C") if layout else axis,
        bias_data=index,
        double_rounding=report.tflite_double_rounding,
        requantize=out.id,
    )


def _check_bound(report, sequence, bias):
    """Bound the bias, pre-multiply shift and final zero-point addition."""
    anchor, _, out = (report.workloads[c.workload_id] for c in sequence)
    qa, qo = out.quantization
    # Relay skips the fixed-point product for identical rank-zero constants.
    # An equal-valued per-channel vector still uses a left shift for ratio 1.
    shift = 0
    if out.inputs[1].shape or out.inputs[3].shape or qa.scale != qo.scale:
        mantissa, exponent = frexp(max(qa.scale) / qo.scale[0])
        if int(mantissa * (1 << 31) + 0.5) == 1 << 31:
            exponent += 1
        shift = max(0, exponent)
    bounds = anchor.accumulator
    low = bounds.lower + int(bias.min())
    high = bounds.upper + int(bias.max())
    # The positive Q31 high product and any right shift can only reduce
    # magnitude. Reserve room for the zero point before the final clip.
    zero = qo.zero_point[0]
    if (
        shift > 30
        or (low << shift) + min(0, zero) < -(2 ** 31)
        or (high << shift) + max(0, zero) > 2 ** 31 - 1
    ):
        raise ValueError("fused bias or requantization may overflow int32")


def segments(report, region, option, occurrences, calls):
    """Partition an extraction column. Every source ID is covered exactly once."""
    residuals = {}
    absorbed = set()
    if any(impl.residual for impl in option.implementations):
        from .choices import Implementation
        from .residual import regions

        choices = dict(zip(region.calls, option.implementations))
        available = {ids[0]: (ids, info) for ids, info in regions(report)}
        for name, impl in choices.items():
            if not impl.residual:
                continue
            if name not in available:
                raise ValueError("unsupported residual anchor")
            names, info = available[name]
            for other in names[1:]:
                if other not in choices or choices[other] != Implementation():
                    raise ValueError("conflicting implementation inside residual")
            residuals[names[-1]] = (names, impl, info)
            absorbed.update(names[:-1])
    i = 0
    while i < len(region.calls):
        impl = option.implementations[i]
        if region.calls[i] in absorbed:
            i += 1
            continue
        if region.calls[i] in residuals:
            yield residuals[region.calls[i]]
            i += 1
            continue
        n = 3 if impl.fuse else 1
        names = region.calls[i : i + n]
        info = None
        if impl.fuse:
            seq = [occurrences[name] for name in names]
            info = policy(report, seq, impl.layout)
            idx = info["bias_data"]
            bias = calls[names[1]].args[1 - idx]
            if not isinstance(bias, relay.Constant):
                raise ValueError("fusion requires a constant bias")
            _check_bound(report, seq, bias.data.numpy())
            for part in option.implementations[i + 1 : i + n]:
                if (
                    part.kernel
                    or part.layout
                    or part.im2col
                    or part.qnn
                    or part.fuse
                    or part.crt
                    or part.residual
                ):
                    raise ValueError("conflicting implementation inside fused epilogue")
                original = report.workloads[seq[0].workload_id].attributes.get("out_layout")
                wanted = impl.layout.output if impl.layout else original
                if (part.activation.data if part.activation else original) != wanted:
                    raise ValueError("incompatible epilogue layout")
        yield names, impl, info
        i += n


def compose(pieces, calls, info):
    """Join independently checked primitives after canonicalizing the output arithmetic.

    Keeping the exact Relay fixed-point operations avoids any pattern matcher having to
    infer the rounding policy from a flattened QNN input list.
    """
    base = pieces[0]
    params = list(base.function.params)
    args = list(base.arguments)
    body = base.function.body
    for pos, (part, call, index) in enumerate(zip(pieces[1:], calls[1:], (info["bias_data"], 0))):
        if pos == 0 and base.compensation is not None:
            from .qnn import checked_bias

            # The raw dot already has a per-output add. Pass b - za*sum(w)
            # as its only bias, keeping the checked requantize unchanged.
            i = base.compensation
            bias = call.args[1 - index].data.numpy().reshape(-1)
            args[i] = relay.const(checked_bias(args[i].data.numpy(), bias))
            continue
        fn = part.function
        body = relay.bind(fn.body, {fn.params[index]: body})
        for i, (param, arg) in enumerate(zip(fn.params, part.arguments)):
            if i == index:
                continue
            value = call.args[arg] if isinstance(arg, int) else arg
            if not isinstance(value, relay.Constant):
                raise ValueError("fused arguments must be offline constants")
            params.append(param)
            args.append(value)
    fn = relay.Function(params, body).with_attr("Primitive", 1)
    typed = relay.transform.InferType()(tvm.IRModule({"main": fn}))
    typed = relay.transform.InferType()(relay.transform.SimplifyExpr()(typed))
    return replace(base, function=typed["main"], arguments=tuple(args), fusion=info)


def fused_trace(extraction, task_id):
    """Offer a scalar reduction at the final store instead of a full INT32 activation.

    Only inline the pointwise tail. Preserve the native fixed-point ops, reduction
    order, any separate weight sums and the late TFLite rounding transformation.
    This is an optional schedule. The unscheduled compute remains the input to MS.
    """
    task = next((t for t in extraction.study.tasks if t.id == task_id), None)
    if task is None or "fusion" not in task.options or task.schedule != "serial":
        raise ValueError(f"{task_id} is not a fused serial task")
    program = extraction.tasks[task_id].dispatched[0]
    sch = tvm.tir.Schedule(program, seed=1, debug_mask="all")
    local_accumulator(sch)
    sch.enter_postproc()
    return sch.trace


def local_accumulator(sch):
    """Keep the one reduction local to the consumer's scalar output loop."""
    blocks = list(sch.get_child_blocks(sch.get_block("root")))
    reductions = [i for i, b in enumerate(blocks) if sch.get(b).init is not None]
    anchors = [blocks[i] for i in reductions if sch.get(blocks[i]).name_hint.startswith("flex_")]
    if len(anchors) != 1 or reductions[-1] >= len(blocks) - 1:
        raise ValueError("expected one fused FLEX reduction with a pointwise tail")
    for block in blocks[reductions[-1] + 1 : -1]:
        sch.compute_inline(block)
    sch.compute_at(anchors[0], sch.get_loops(blocks[-1])[-1], preserve_unit_loops=True)
