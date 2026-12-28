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

"""A fixed schedule for complete, contiguous FLEX update tiles."""

from tvm import te, tir
from tvm.flex.intrin.match import target_checks

_TAG = "flex_cpu.packed_dense"
_POSITION_TAG = "flex_cpu.packed_positions"


def _positions(data, weight, m, n, k, reduction, attrs, lanes):
    """Expose the transposed activation panel and a contiguous position tile."""
    panel = te.compute(
        (m // lanes, reduction, lanes),
        lambda g, r, p: data[lanes * g + p, r],
        name="flex_positions",
    )
    r = te.reduce_axis((0, reduction), "r")
    values = te.compute(
        (m // lanes, n, lanes),
        lambda g, j, p: te.sum(
            panel[g, r, p].astype("int32") * weight[j, r // k, 0, r % k].astype("int32"), axis=r
        ),
        name="flex_packed_dense",
        attrs=attrs,
    )
    return te.compute(
        (m, n),
        lambda i, j: values[i // lanes, j, i % lanes],
        name="flex_scatter_positions",
        tag=_POSITION_TAG,
        attrs=attrs,
    )


def packed_dense(data, weight, state, entry_id):
    """Compute dense using a [N/n, K/k, n, k] weight tensor, exposing identity to TIR."""
    kernel = state.profile.catalog.get(entry_id)
    problems = list(target_checks(kernel, state, compute_only=True))
    if problems:
        raise ValueError(f"{entry_id}: {problems[0].detail}")
    op = kernel.instruction.op
    if len(data.shape) != 2 or len(weight.shape) != 4:
        raise ValueError("packed dense requires a matrix and a rank-four packed weight")
    m, reduction = map(int, data.shape)
    blocks, tiles, n, k = map(int, weight.shape)
    channels = kernel.instruction.layout.rhs_order == "kn"
    if (
        m % op.m
        or reduction % op.k
        or (op.reduction == "initialize" and reduction != op.k)
        or (data.dtype, weight.dtype, n, k, reduction)
        != (
            op.lhs,
            op.rhs,
            op.n,
            1 if channels else op.k,
            tiles * k,
        )
    ):
        raise ValueError("packed dense shape or dtype disagrees with intrinsic")
    attrs = {
        "flex.kernel_id": kernel.id,
        "flex.kernel_digest": kernel.digest,
        "flex.instruction": kernel.instruction.digest,
        "flex.family": kernel.family,
        "flex.options": kernel.options.to_json(),
        "flex.runtime": state.runtime.mode,
    }
    if kernel.instruction.layout.lhs_order == "km":
        return _positions(data, weight, m, blocks, k, reduction, attrs, op.m)
    r = te.reduce_axis((0, reduction), "r")

    def compute(i, j):
        a = data[i, r].astype(op.accumulator)
        b = weight[j // n, r // k, j % n, r % k].astype(op.accumulator)
        return te.sum(a * b, axis=r)

    return te.compute(
        (m, blocks * n),
        compute,
        name="flex_packed_dense",
        tag=_TAG,
        attrs=attrs,
    )


def _te_intrinsic(binding):
    from tvm.flex.intrin.tensorize import update

    op = binding.kernel.instruction.op
    layout = binding.kernel.instruction.layout
    columns = layout.rhs_order == "kn"
    positions = layout.lhs_order == "km"
    lanes = op.m if positions else op.n
    a = te.placeholder((op.k, lanes) if positions else (op.k,), op.lhs, "tile_a")
    b = te.placeholder((op.k, lanes, 1) if columns else (op.n, op.k), op.rhs, "tile_b")
    r = te.reduce_axis((0, op.k), "k")

    def product(j):
        x = a[r, j] if positions else a[r]
        w = b[r, j, 0] if columns else b[0 if positions else j, r]
        return te.sum(x.astype(op.accumulator) * w.astype(op.accumulator), axis=r)

    c = te.compute((lanes,), product, name="tile_acc")

    def emit(ins, outs):
        acc = outs[0]
        if op.reduction == "initialize":
            return update(binding, ins[0], ins[1], acc)
        zeros = [acc.vstore([j], tir.const(0, op.accumulator)) for j in range(lanes)]
        reset = tir.SeqStmt(zeros) if lanes > 1 else zeros[0]
        step = update(binding, ins[0], ins[1], acc)
        return tir.SeqStmt([reset, step]), reset, step

    return te.decl_tensor_intrin(
        c.op, emit, name=binding.name, default_buffer_params={"offset_factor": 1}
    )


def schedule_packed_dense(outs, state):
    """Tensorize the spatial and reduction tile while leaving outer loops serial."""
    from tvm.flex import FlexTargetError
    from tvm.flex.intrin.tensorize import register

    schedule = te.create_schedule([out.op for out in outs])
    for stage in schedule.stages:
        op = stage.op
        if op.tag not in (_TAG, _POSITION_TAG):
            continue
        try:
            binding = register(state, str(op.attrs["flex.kernel_id"]))
        except ValueError as err:
            raise FlexTargetError(str(err)) from err
        if binding.kernel.digest != str(op.attrs["flex.kernel_digest"]):
            raise ValueError("kernel definition changed after compute construction")
        tile = binding.kernel.instruction.op
        i, j = op.axis
        if op.tag == _POSITION_TAG:
            values = op.input_tensors[0]
            panel = values.op.input_tensors[0]
            group, slot = stage.split(i, factor=tile.m)
            stage.reorder(group, j, slot)
            schedule[panel].compute_at(stage, group)
            inner = schedule[values]
            inner.compute_at(stage, j)
            batch, channel, lane = values.op.axis
            if tile.reduction == "update":
                ro, ri = inner.split(values.op.reduce_axis[0], factor=tile.k)
                inner.reorder(batch, channel, ro, lane, ri)
            inner.tensorize(lane, _te_intrinsic(binding))
            stage.pragma(group, binding.artifact.pragma, binding.artifact.payload)
            continue
        jo, ji = stage.split(j, factor=tile.n)
        if tile.reduction == "update":
            ro, ri = stage.split(op.reduce_axis[0], factor=tile.k)
            stage.reorder(i, jo, ro, ji, ri)
        stage.tensorize(ji, _te_intrinsic(binding))
        stage.pragma(i, binding.artifact.pragma, binding.artifact.payload)
    return schedule
