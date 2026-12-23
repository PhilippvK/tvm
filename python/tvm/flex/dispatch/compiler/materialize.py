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

from dataclasses import dataclass
from typing import Optional, Tuple

from tvm import relay

from ...intrin.lowering import packed_call, packed_weight, weight_view


@dataclass(frozen=True)
class Primitive:
    """One physical invocation. An argument is an original operand index or offline constant."""

    function: relay.Function
    arguments: Tuple[object, ...]
    packing: Optional[str]


def _parameter(index, expr):
    if isinstance(expr, relay.Constant):
        ty = relay.TensorType(expr.data.shape, str(expr.data.dtype))
    else:
        ty = expr.checked_type
    if not isinstance(ty, relay.TensorType) or any(not hasattr(dim, "value") for dim in ty.shape):
        raise ValueError("FLEX extraction needs statically shaped tensor operands")
    return relay.var(f"p{index}", type_annotation=ty)


def primitive(call, occurrence, assessment, graph, constants, kernel_id):
    """Lift constant arguments out of the function so measurement reuse is explicit."""
    work = assessment.report.workloads[occurrence.workload_id]
    state = assessment.resolution
    packing = None
    if kernel_id is None:
        args = tuple(range(len(call.args)))
        params = [_parameter(i, arg) for i, arg in enumerate(call.args)]
        body = relay.Call(call.op, params, call.attrs, call.type_args, call.span)
    else:
        layer = next(layer for layer in assessment.layers if layer.occurrence_id == occurrence.id)
        candidate = next((c for c in layer.candidates if c.kernel_id == kernel_id), None)
        if candidate is None or candidate.reasons:
            raise ValueError(f"{occurrence.id} cannot use {kernel_id}")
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
            packing = "NK-nk"
        params = [data, weight]
        body = packed_call(data, view, state, candidate, kernel, work, call.span)
    fn = relay.Function(params, body).with_attr("Primitive", 1)
    return Primitive(fn, args, packing)
