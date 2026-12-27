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

"""Typed Relay primitives shared by extraction and strict lowering."""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import tvm
from tvm import relay

from ...target.legality import _checked_graph
from ..layouts import logical_layouts, physical_workload

from ...intrin.lowering import packed_call, packed_weight, weight_view


@dataclass(frozen=True)
class Primitive:
    """One physical invocation. An argument is an original operand index or offline constant."""

    function: relay.Function
    arguments: Tuple[object, ...]
    packing: Optional[str]
    physical: Optional[str]
    direct: Optional[dict] = None
    fusion: Optional[dict] = None
    compensation: Optional[int] = None


def _parameter(index, expr):
    if isinstance(expr, relay.Constant):
        ty = relay.TensorType(expr.data.shape, str(expr.data.dtype))
    else:
        ty = expr.checked_type
    if not isinstance(ty, relay.TensorType) or any(not hasattr(dim, "value") for dim in ty.shape):
        raise ValueError("FLEX extraction needs statically shaped tensor operands")
    return relay.var(f"p{index}", type_annotation=ty)


class _LiftConstants(relay.ExprMutator):
    """Keep generated compensation constants at the primitive boundary."""

    def __init__(self, parameters, arguments):
        super().__init__()
        self.parameters = list(parameters)
        self.arguments = list(arguments)

    def visit_call(self, call):
        if getattr(call.op, "name", "") in ("qnn.dense", "qnn.conv2d"):
            # Preserve scalar zero-point literals for a genuine raw signed dot.
            args = [
                a
                if i in (2, 3) and isinstance(a, relay.Constant) and not a.data.shape
                else self.visit(a)
                for i, a in enumerate(call.args)
            ]
            return relay.Call(call.op, args, call.attrs, call.type_args, call.span)
        return super().visit_call(call)

    def visit_constant(self, const):
        # Also lift scalars. A zero-dimensional TE compute would otherwise
        # introduce a constant block in the middle of the tensorization trace.
        param = _parameter(len(self.parameters), const)
        self.parameters.append(param)
        self.arguments.append(const)
        return param


def finish(primitive, fn):
    """Finalize the prototype after QNN canonicalization has consumed metadata."""
    lift = _LiftConstants(fn.params, primitive.arguments)
    body = lift.visit(fn.body)
    func = relay.Function(lift.parameters, body).with_attr("Primitive", 1)
    return replace(primitive, function=func, arguments=tuple(lift.arguments))


def _physical(call, occurrence, assessment, graph, constants, layout, target, runtime, config):
    """Infer and assess a fresh typed convolution before using its kernel evidence."""
    original = assessment.report.workloads[occurrence.workload_id]
    view = physical_workload(original, layout)
    if view == original:
        return call, occurrence, assessment, graph, None
    attrs = {str(k): call.attrs[k] for k in call.attrs.keys()}
    attrs.update(data_layout=layout.data, kernel_layout=layout.kernel, out_layout=layout.output)
    attrs = tvm.ir.make_node(str(call.attrs.type_key), **attrs)
    data = relay.var("data", shape=view.inputs[0].shape, dtype=view.inputs[0].dtype)
    weight = call.args[1]
    converted = None
    before = original.attributes["kernel_layout"]
    if layout.kernel != before:
        source = occurrence.arguments[1].source
        if source not in graph.arrays:
            raise ValueError("kernel layout permutation requires a constant weight")
        key = ("transpose", source, before, layout.kernel)
        if key not in constants:
            order = tuple(before.index(c) for c in layout.kernel)
            constants[key] = relay.const(graph.arrays[source].transpose(order).copy())
        converted = weight = constants[key]
    elif not isinstance(weight, relay.Constant):
        weight = _parameter(1, weight)
    expr = relay.Call(
        call.op, [data, weight, *list(call.args)[2:]], attrs, call.type_args, call.span
    )
    typed, physical, checked = _checked_graph(
        tvm.IRModule.from_expr(expr), {}, target, runtime, config
    )
    if len(checked.report.occurrences) != 1 or checked.report.occurrences[0].workload_id != view.id:
        raise ValueError(
            f"{occurrence.id} transformed workload disagrees with its channel or arithmetic contract"
        )
    return typed["main"].body, checked.report.occurrences[0], checked, physical, converted


def _remap_activation(call, spec, params, args):
    """Apply the proven axis permutation to data, metadata and offline broadcast bias."""
    index = spec.index
    ty = params[index].type_annotation
    shape = [ty.shape[spec.source.index(c)] for c in spec.data]
    params[index] = relay.var(f"p{index}", shape=shape, dtype=ty.dtype)
    op = str(call.op.name)
    if op in ("nn.bias_add", "qnn.requantize"):
        attrs = {str(k): call.attrs[k] for k in call.attrs.keys()}
        # Scalar requantization is independent of axis, including its default -1.
        attrs["axis"] = spec.data.index("C")
        return tvm.ir.make_node(str(call.attrs.type_key), **attrs)
    if op == "add":
        other = 1 - index
        value = call.args[other]
        if not isinstance(value, relay.Constant):
            raise ValueError("broadcast add needs a constant operand")
        target = [1] * 4
        target[spec.data.index("C")] = -1
        args[other] = relay.const(value.data.numpy().reshape(target))
        params[other] = _parameter(other, args[other])
    return call.attrs


def primitive(call, occurrence, assessment, graph, constants, impl, target, runtime, config):
    """Lift constant arguments out of the function so measurement reuse is explicit."""
    name = occurrence.id
    kernel_id = impl.kernel
    converted = None
    if impl.layout:
        call, occurrence, assessment, graph, converted = _physical(
            call, occurrence, assessment, graph, constants, impl.layout, target, runtime, config
        )
    work = assessment.report.workloads[occurrence.workload_id]
    if impl.crt is not None:
        from .crt import make

        if bool(work.quantization) != bool(impl.qnn):
            raise ValueError("CRT requires an explicit direct QNN choice for quantized reductions")
        return make(call, occurrence, work, constants, impl.crt, assessment.resolution)
    if impl.im2col is not None:
        from .im2col import make

        return make(call, occurrence, work, constants, impl.im2col)
    state = assessment.resolution
    packing = None
    direct = None
    if kernel_id is None:
        # Keep QNN scales and zero points in the body until canonicalization.
        # Data and weights stay explicit so a constant can be packed or shared.
        op = str(call.op.name)
        count = len(call.args)
        if op.startswith("qnn."):
            count = 2 if op in ("qnn.conv2d", "qnn.dense", "qnn.add") else 1
        data = list(call.args)[:count]
        metadata = list(call.args)[count:]
        if not all(isinstance(arg, relay.Constant) for arg in metadata):
            raise ValueError(f"{name} requires static quantization parameters")
        args = list(range(count))
        if converted is not None:
            args[1] = converted
            packing = "transpose"
        params = [_parameter(i, arg) for i, arg in enumerate(data)]
        attrs = call.attrs
        if impl.activation:
            attrs = _remap_activation(call, impl.activation, params, args)
        if impl.qnn:
            from .qnn import reduction

            body, direct = reduction(call, work, params, metadata)
        else:
            body = relay.Call(call.op, params + metadata, attrs, call.type_args, call.span)
    else:
        layer = next(layer for layer in assessment.layers if layer.occurrence_id == occurrence.id)
        candidate = next((c for c in layer.candidates if c.kernel_id == kernel_id), None)
        if candidate is None or candidate.reasons:
            why = (
                "unavailable" if candidate is None else ", ".join(r.code for r in candidate.reasons)
            )
            raise ValueError(f"{name} cannot use {kernel_id}: {why}")
        kernel = state.profile.catalog.get(kernel_id)
        source = occurrence.arguments[1].source
        packed = packed_weight(graph.arrays, constants, source, candidate, kernel, work)
        data = _parameter(0, call.args[0])
        if packed is None:
            args = (0, 1)
            weight = _parameter(1, call.args[1])
            view = weight_view(weight, work, kernel)
        else:
            args = (0, packed)
            weight = view = _parameter(1, packed)
            packing = "NK-" + kernel.instruction.layout.rhs_order
        params = [data, weight]
        body = packed_call(data, view, state, candidate, kernel, work, call.span)
    fn = relay.Function(params, body)
    return Primitive(fn, tuple(args), packing, work.id, direct)


def conversion_primitive(report, conversion):
    """Create one fixed view at the actual shape of the producing edge."""
    for occ in report.occurrences:
        work = report.workloads[occ.workload_id]
        if occ.id == conversion.edge.source:
            tensor = work.outputs[conversion.edge.port]
        elif (
            occ.arguments
            and occ.arguments[0] == conversion.edge
            and "data_layout" in work.attributes
        ):
            tensor = work.inputs[0]
        else:
            continue
        axes = tensor.axes or logical_layouts(report).get(conversion.edge)
        if not axes:
            continue
        shape = tuple(tensor.shape[axes.index(axis)] for axis in conversion.before)
        p = relay.var("data", shape=shape, dtype=tensor.dtype)
        view = relay.layout_transform(p, conversion.before, conversion.after)
        fn = relay.Function([p], view)
        return Primitive(fn, (0,), None, None)
    raise ValueError(f"unknown source layout for {conversion.id}")
