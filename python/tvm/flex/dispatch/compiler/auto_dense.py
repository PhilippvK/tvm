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

"""Deployment-aware intrinsic tiling. Keep sampled loops in the executable program."""
from dataclasses import dataclass

import tvm
from tvm import tir, meta_schedule as ms
from tvm.meta_schedule.postproc import PyPostproc
from tvm.meta_schedule.utils import derived_object

from ...intrin.native import panel_for
from ...intrin.panel_tensor import register_panel
from ...intrin.tensorize import register
from ..space.blocks import check_kernel
from .extraction import _tir_digest

BLOCK = "flex_packed_dense"
AUTO = "meta_schedule.auto_tensorize"
PLAN = "flex.spatial_plan"
STRUCTURES = ("SSRSRS", "SSRS", "SSSRSRS")


def contraction(mod, entry):
    """Prove the only eligible init, axes and complete K before blockization.

    In v0.18 Tensorize does not compare the init lifted to the enclosing block.
    Never rely on the inner match alone for a kernel that overwrites C.
    """
    sch = tir.Schedule(mod)
    block = sch.get(sch.get_block(BLOCK))
    init = block.init
    if not (
        isinstance(init, tir.BufferStore)
        and isinstance(init.value, tir.IntImm)
        and int(init.value) == 0
        and len(block.writes) == 1
        and init.buffer.same_as(block.writes[0].buffer)
        and isinstance(block.body, tir.BufferStore)
        and block.body.buffer.same_as(init.buffer)
        and tvm.ir.structural_equal(init.indices, block.body.indices)
    ):
        raise ValueError("dense reduction must initialize its output from zero")
    if len(block.iter_vars) != 3 or [i.iter_type for i in block.iter_vars] != [0, 0, 2]:
        raise ValueError("expected two spatial axes and one reduction")
    m, n, k = (int(i.dom.extent) for i in block.iter_vars)
    op = entry.instruction.op
    if (
        not entry.native
        or min(m, n, k) < 1
        or m % op.m
        or n % op.n
        or not entry.accepts_reduction(k)
    ):
        raise ValueError("a dense kernel requires complete aligned tiles")
    return m, n, k


@dataclass(frozen=True)
class _Plan:
    entry: object
    name: str
    workers: int
    k: int
    max_rows: int
    artifact: object = None


def _spec(ex, task):
    state = ex.assessment.resolution
    if not task.kernel or ex.deployment is None or task.packing != "NK-nk":
        raise ValueError("expected a deployed packed dense")
    mod = ex.tasks[task.id].dispatched[0]
    entry = state.profile.catalog.get(task.kernel.id)
    if entry.digest != task.kernel.digest or _tir_digest(mod) != task.tir:
        raise ValueError("stale dense task")
    workers = task.execution.threads
    sch = tir.Schedule(mod)
    check_kernel(sch.get(sch.get_block(BLOCK)), entry, state)
    m, n, k = contraction(mod, entry)
    op = entry.instruction.op
    if (m // op.m) * (n // op.n) % workers:
        raise ValueError("uneven complete tiles for the worker group")
    if entry.is_panel:
        panel = panel_for(entry)
        rows = min(8, m // op.m)
        if panel.pack_symbol:
            rows = min(rows, ex.study.snapshot.resources.scratch_bytes // (workers * k * op.m))
        if not rows:
            raise ValueError("insufficient scratch for a full reduction")
        return _Plan(entry, register_panel(entry, k), workers, k, rows)
    binding = register(state, entry.id, embed_import=False)
    return _Plan(entry, binding.name, workers, k, 1, binding.artifact)


def _spatial(spec, flags):
    """Blockize a whole reduction, then sample only disjoint spatial loops.

    MLTWithIntrin requires variable-only description indices. The packed
    reduction indexes its B tile by both r//step and r%step. Keep them intact.
    """
    op = spec.entry.instruction.op

    def make(sch):
        block = sch.get_block(BLOCK)
        i, j, r = sch.get_loops(block)
        mo, mi = sch.split(i, [None, op.m])
        no, ni = sch.split(j, [None, op.n])
        sch.reorder(mo, no, mi, ni, r)
        outer = sch.blockize(mi, preserve_unit_iters=False)
        sch.annotate(outer, AUTO, spec.name)
        sch.annotate(outer, PLAN, flags)
        mx = sch.sample_perfect_tile(mo, n=2, max_innermost_factor=spec.max_rows)
        nx = sch.sample_perfect_tile(no, n=3, max_innermost_factor=16)
        sch.split(mo, mx)
        sch.split(no, nx)
        return sch

    return ms.space_generator.ScheduleFn(make, sch_rules=[], postprocs=[], mutator_probs={})


def _size(sch, loop):
    return int(sch.get(loop).extent)


def _workers(sch, loops, count, cyclic=False):
    work = sch.fuse(*loops)
    if _size(sch, work) % count:
        raise ValueError("incomplete worker partition")
    if cyclic:
        chunk, worker = sch.split(work, [None, count])
        sch.reorder(worker, chunk)
    else:
        worker, chunk = sch.split(work, [count, None])
    sch.parallel(worker)
    return worker, chunk


def _panel(sch, block, spec):
    mo, row, part, cb, col = sch.get_loops(block)
    flags = int(sch.get(block).annotations[PLAN])
    if not 0 <= flags < 8 or _size(sch, row) > spec.max_rows:
        raise ValueError("invalid panel grouping or storage")
    sch.unannotate(block, PLAN)
    aligned = (row, col) if flags & 1 else (col, row)
    sch.reorder(mo, part, cb, *aligned)
    _, chunk = _workers(sch, (mo, part), spec.workers, flags & 2)
    if flags & 4:
        sch.unroll(col)
    if spec.entry.native.pack_symbol:
        cache = sch.cache_read(block, 0, "global")
        sch.compute_at(cache, chunk, preserve_unit_loops=True)
        a, b = sch.get_loops(cache)[-2:]
        m = spec.entry.instruction.op.m
        if _size(sch, a) != m * _size(sch, row) or _size(sch, b) != spec.k:
            raise ValueError("packing must cover just the private row group")
        _, tile = sch.split(a, [None, m])
        sch.tensorize(tile, spec.name + "_pack", preserve_unit_iters=False)
    sch.tensorize(block, spec.name, preserve_unit_iters=False)


def _update(sch, block, spec):
    inner = sch.get(sch.get_block(BLOCK))
    structure = str(inner.annotations.get("meta_schedule.tiling_structure", ""))
    if structure not in STRUCTURES:
        raise ValueError("missing MLT annotation")
    loops = sch.get_loops(block)
    pos = 2 * structure.index("R")
    reduce = loops[pos]
    worker, _ = _workers(sch, loops[:pos], spec.workers)
    sch.decompose_reduction(block, reduce)
    sch.tensorize(block, spec.name)
    # Keep one import outside the loops. Deployment still verifies the call and payload.
    sch.annotate(worker, "pragma_" + spec.artifact.pragma, spec.artifact.payload)


def _finish(sch, spec):
    block = sch.get_block(BLOCK + "_o")
    if str(sch.get(block).annotations.get(AUTO, "")) != spec.name:
        raise ValueError("missing or incorrect tensorization owner")
    sch.unannotate(block, AUTO)
    if spec.entry.is_panel:
        _panel(sch, block, spec)
    else:
        _update(sch, block, spec)


@derived_object
class _Strict(PyPostproc):
    """A missing MLT match or failed rewrite must not be timed as tensorized."""

    def __init__(self, spec):
        self.spec = spec

    def _initialize_with_tune_context(self, context):
        pass

    def apply(self, sch):
        try:
            _finish(sch, self.spec)
            return True
        except (ValueError, tvm.error.TVMError):
            return False

    def clone(self):
        return _Strict(self.spec)


def dense_context(extraction, task_id, *, seed=1, search_strategy=None):
    """Use one native generator union and shared postprocessor for a physical task."""
    task = next(t for t in extraction.study.tasks if t.id == task_id)
    spec = _spec(extraction, task)
    if spec.entry.is_panel:
        children = [_spatial(spec, i) for i in range(8)]
    else:
        children = [
            ms.space_generator.PostOrderApply(
                sch_rules=[
                    ms.schedule_rule.MultiLevelTilingWithIntrin(
                        spec.name, structure, max_innermost_factor=64
                    )
                ],
                postprocs=[],
                mutator_probs={},
            )
            for structure in STRUCTURES
        ]
    return ms.TuneContext(
        mod=extraction.tasks[task_id].dispatched[0],
        target=extraction.target,
        task_name=task_id,
        rand_state=seed,
        num_threads=1,
        search_strategy=search_strategy,
        space_generator=ms.space_generator.SpaceGeneratorUnion(
            children,
            sch_rules=[],
            postprocs=[_Strict(spec)],
            mutator_probs={ms.mutator.MutateTileSize(): 1.0},
        ),
    )
