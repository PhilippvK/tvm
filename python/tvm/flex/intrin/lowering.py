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

"""Translate proven source occurrences to the internal packed contraction."""

import tvm
from tvm import relay

from .packing import pack_weight


def packed_weight(arrays, constants, source, candidate, kernel, work):
    """Reuse the transformed content for one physical weight view, or request a dynamic view."""
    data = arrays.get(source)
    tile = kernel.instruction.op
    if data is None:
        # One lane is already contiguous. This is a shape-only view.
        if candidate.packed_bytes or tile.n != 1 or candidate.shifts[1]:
            raise ValueError("missing constant evidence for offline weight tiling")
        return None

    key = source, kernel.digest, candidate.shifts[1], work.op
    if key not in constants:
        if work.op == "conv2d":
            # Verified 1x1 HWIO -> NK.
            data = data[0, 0].T
        if candidate.shifts[1]:
            data = (data.astype("int16") + candidate.shifts[1]).astype(tile.rhs)
        packed = pack_weight(data, kernel, capacity=data.nbytes)
        constants[key] = relay.const(packed)
    return constants[key]


def weight_view(weight, work, kernel):
    """The one-lane packed shape aliases the existing weight matrix."""
    tile = kernel.instruction.op
    return relay.reshape(weight, (work.gemm.n, work.gemm.k // tile.k, 1, tile.k))


def packed_call(data, packed, state, candidate, kernel, work, span=None):
    """Build the same checked contraction for automatic and planned lowering."""
    if work.op == "conv2d":
        data = relay.reshape(data, (work.gemm.m, work.gemm.k))
    if candidate.shifts[0]:
        # exact_recode proved the full interval and the centered zero point.
        shifted = relay.cast(data, "int16") + relay.const(candidate.shifts[0], "int16")
        data = relay.cast(shifted, kernel.instruction.op.lhs)
    attrs = tvm.ir.make_node(
        "relay.attrs.FlexPackedDenseAttrs",
        kernel_id=kernel.id,
        kernel_digest=kernel.digest,
        runtime_mode=state.runtime.mode,
    )
    result = relay.Call(tvm.ir.Op.get("nn.flex_packed_dense"), [data, packed], attrs, [], span)
    if work.op == "conv2d":
        result = relay.reshape(result, work.outputs[0].shape)
    return result


class _Rewrite(relay.ExprMutator):
    def __init__(self, graph, assessment):
        super().__init__()
        self.graph = graph
        self.state = assessment.resolution
        self.selected = {}
        self.constants = {}
        for layer, occ in zip(assessment.layers, assessment.report.occurrences):
            if layer.selected is not None:
                candidate = next(c for c in layer.candidates if c.kernel_id == layer.selected)
                work = assessment.report.workloads[occ.workload_id]
                self.selected[occ.id] = (candidate, work, occ.arguments[1].source)

    def visit_call(self, call):
        source = getattr(self.graph.refs[call], "source", None)
        if source not in self.selected:
            return super().visit_call(call)
        candidate, work, weight = self.selected[source]
        kernel = self.state.profile.catalog.get(candidate.kernel_id)
        data = self.visit(call.args[0])

        packed = packed_weight(self.graph.arrays, self.constants, weight, candidate, kernel, work)
        if packed is None:
            packed = weight_view(self.visit(call.args[1]), work, kernel)
        return packed_call(data, packed, self.state, candidate, kernel, work, call.span)


def rewrite(typed, graph, assessment):
    """Update only a private, parameter-bound copy with matching occurrence identities."""
    typed["main"] = _Rewrite(graph, assessment).visit(typed["main"])
    return relay.transform.InferType()(typed)
