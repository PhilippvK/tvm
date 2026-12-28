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

"""Mandatory serial lowering for one declared tile. No search decisions are sampled."""

from tvm import tir

from ...intrin.tensorize import register, remove_overwritten_init


def kernel_trace(extraction, task_id):
    """Emit the fixed tile and update sequence for a declared tensorized contraction."""
    task = next((x for x in extraction.study.tasks if x.id == task_id), None)
    if task is None or task.kernel is None or task.schedule != "tensorize":
        raise ValueError(f"{task_id} is not a tensorizable kernel task")
    binding = register(extraction.assessment.resolution, task.kernel.id)
    mod = extraction.tasks[task_id].dispatched[0]
    sch = tir.Schedule(mod, seed=1, debug_mask="all")
    tensorize_update(sch, sch.get_block("flex_packed_dense"), binding)
    sch.enter_postproc()
    return sch.trace


def tensorize_update(sch, block, binding, *, column=-1):
    """Keep arbitrary outer spatial loops and tensorize the complete inner update."""
    op = binding.kernel.instruction.op
    layout = binding.kernel.instruction.layout
    positions = layout.lhs_order == "km"
    *spatial, red = sch.get_loops(block)
    fresh = op.reduction == "initialize"
    if fresh:
        # TIR blockize hoists the init, and the 0.18 tensorize
        # comparator does not compare the hoisted init expression.
        original = sch.get(block)
        init = original.init
        if (
            int(sch.get(red).extent) != op.k
            or int(original.iter_vars[-1].dom.extent) != op.k
            or not isinstance(init, tir.BufferStore)
            or not isinstance(init.value, tir.IntImm)
            or int(init.value) != 0
            or not init.buffer.same_as(original.writes[0].buffer)
        ):
            raise ValueError("initializing intrinsic needs a complete reduction from zero")
        outer, inner = [], red
    else:
        partial, inner = sch.split(red, factors=[None, op.k])
        outer = [partial]
    if positions:
        # Keep the 16 adjacent positions together under either MN or NM
        # ordering. Only the group and channel loops participate in tiling.
        tile = spatial.pop()
        sch.reorder(*spatial, *outer, tile, inner)
        group = spatial[-2] if column == -1 else spatial[-1]
        sch.compute_at(sch.get_block("flex_positions"), group)
        sch.reverse_compute_at(sch.get_block("flex_scatter_positions"), spatial[-1])
    elif op.n > 1:
        spatial[column], lanes = sch.split(spatial[column], factors=[None, op.n])
        sch.reorder(*spatial, *outer, lanes, inner)
        tile = lanes
    else:
        tile = inner
    if not fresh:
        sch.decompose_reduction(block, outer[0])
    sch.tensorize(tile, binding.name, preserve_unit_iters=False)
    return spatial[0]


def lower_replayed_tile(ex, task, mod, *, embed_import):
    """Run provider-specific lowering only on a verified native schedule."""
    if task.kernel is None or task.kernel.provider != "pie_qacc_i8_v1":
        return mod
    state = ex.assessment.resolution
    if state.profile.catalog.get(task.kernel.id).instruction.op.reduction != "initialize":
        return mod
    binding = register(state, task.kernel.id, embed_import=embed_import)
    return remove_overwritten_init(mod, binding)


def checked_binding(ex, task, record):
    """Resolve the actual implementation in this process only after history filtering."""
    if task.kernel is None:
        return not record.intrinsics
    binding = register(ex.assessment.resolution, task.kernel.id)
    return record.intrinsics == [binding.name] and task.kernel.digest == binding.kernel.digest
