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
    if m % op.m or (data.dtype, weight.dtype, n, k, reduction) != (
        op.lhs,
        op.rhs,
        op.n,
        op.k,
        tiles * k,
    ):
        raise ValueError("packed dense shape or dtype disagrees with intrinsic")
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
        attrs={
            "flex.kernel_id": kernel.id,
            "flex.kernel_digest": kernel.digest,
            "flex.instruction": kernel.instruction.digest,
            "flex.family": kernel.family,
            "flex.options": kernel.options.to_json(),
            "flex.runtime": state.runtime.mode,
        },
    )


def _te_intrinsic(binding):
    from tvm.flex.intrin.tensorize import update

    op = binding.kernel.instruction.op
    a = te.placeholder((op.k,), op.lhs, "tile_a")
    b = te.placeholder((op.n, op.k), op.rhs, "tile_b")
    r = te.reduce_axis((0, op.k), "k")
    c = te.compute(
        (op.n,),
        lambda j: te.sum(a[r].astype(op.accumulator) * b[j, r].astype(op.accumulator), axis=r),
        name="tile_acc",
    )

    def emit(ins, outs):
        acc = outs[0]
        zeros = [acc.vstore([j], tir.const(0, op.accumulator)) for j in range(op.n)]
        reset = tir.SeqStmt(zeros) if op.n > 1 else zeros[0]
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
        if op.tag != _TAG:
            continue
        try:
            binding = register(state, str(op.attrs["flex.kernel_id"]))
        except ValueError as err:
            raise FlexTargetError(str(err)) from err
        if binding.kernel.digest != str(op.attrs["flex.kernel_digest"]):
            raise ValueError("kernel definition changed after compute construction")
        tile = binding.kernel.instruction.op
        i, j = op.axis
        jo, ji = stage.split(j, factor=tile.n)
        ro, ri = stage.split(op.reduce_axis[0], factor=tile.k)
        stage.reorder(i, jo, ro, ji, ri)
        stage.tensorize(ji, _te_intrinsic(binding))
        stage.pragma(i, binding.artifact.pragma, binding.artifact.payload)
    return schedule
