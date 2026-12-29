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

"""Finite MetaSchedule spaces for whole-reduction native kernels on pinned workers."""

from dataclasses import dataclass
import json

import tvm
from tvm import meta_schedule as ms, tir

from ...intrin.native import panel_for
from .extraction import _tir_digest
from .parallel import group_plan


@dataclass(frozen=True)
class PanelSchedule:
    """Panel counts, worker partition and loop order. Reduction always spans K."""

    rows: int = 1
    columns: int = 1
    splits: int = 1
    rows_first: bool = False
    cyclic: bool = False
    unroll: bool = False

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.rows, self.columns, self.splits)):
            raise ValueError("positive integral panel counts required")
        if any(type(x) is not bool for x in (self.rows_first, self.cyclic, self.unroll)):
            raise ValueError("invalid traversal flags")

    def check(self, m, n, k, panel, workers, scratch):
        """Refuse implicit tails, private scratch overflow or workers with no output."""
        if (
            not panel.fits(m, n, k)
            or m % (panel.m * self.rows)
            or n % (panel.n * self.columns * self.splits)
            or m // (panel.m * self.rows) * self.splits % workers
        ):
            raise ValueError("panel schedule requires complete tiles on every worker")
        if panel.pack_symbol and self.rows * panel.m * k > scratch:
            raise ValueError("insufficient private packing scratch")

    def stamp(self, task):
        fields = (
            self.rows,
            self.columns,
            self.splits,
            int(self.rows_first),
            int(self.cyclic),
            int(self.unroll),
        )
        return f"p1:{task.digest}:" + ",".join(map(str, fields))


def _spec(ex, task):
    if (
        ex.deployment is None
        or task.id not in ex.search_tasks
        or task.schedule != "panel"
        or not task.kernel
    ):
        raise ValueError("not a scheduled panel task")
    state = ex.assessment.resolution
    entry = state.profile.catalog.get(task.kernel.id)
    if entry.digest != task.kernel.digest or task.packing != "NK-nk" or not ex.tune_panels:
        raise ValueError("stale panel kernel")
    return panel_for(entry)


def _task(ex, task_id):
    task = next((x for x in ex.study.tasks if x.id == task_id), None)
    if task is None:
        raise ValueError("missing panel task")
    return task


def _schedule(ex, task, plan):
    """The functional schedule is also the only admitted native trace."""
    panel = _spec(ex, task)
    mod = ex.tasks[task.id].dispatched[0]
    func = mod["main"]
    x, _, y = (func.buffer_map[arg] for arg in func.params)
    m, k = map(int, x.shape)
    workers = task.execution.threads
    plan.check(m, int(y.shape[1]), k, panel, workers, task.private_bytes)
    sch = tir.Schedule(mod, seed=1)
    block = sch.get_block("flex_packed_dense")
    i, j, r = sch.get_loops(block)
    mo, mi, ii = sch.split(i, [None, plan.rows, panel.m])
    part, no, ni, jj = sch.split(j, [plan.splits, None, plan.columns, panel.n])
    inner = (mi, ni) if plan.rows_first else (ni, mi)
    sch.reorder(mo, part, no, *inner, ii, jj, r)
    work = sch.fuse(mo, part)
    if plan.cyclic:
        chunk, worker = sch.split(work, [None, workers])
        sch.reorder(worker, chunk)
    else:
        worker, _ = sch.split(work, [workers, None])
    sch.parallel(worker)
    if plan.unroll:
        sch.unroll(ni)
    sch.enter_postproc()
    sch.annotate(block, "flex.panel", plan.stamp(task))
    return sch


def panel_context(extraction, task_id, plans, *, seed=1, search_strategy=None):
    """Return one native context for a finite set of legal loop choices."""
    task = _task(extraction, task_id)
    _spec(extraction, task)
    plans = tuple(plans)
    if (
        not plans
        or not all(isinstance(p, PanelSchedule) for p in plans)
        or len(plans) != len(set(plans))
    ):
        raise ValueError("expected distinct panel schedules")
    # Fail on the Python side before entering a native callback.
    schedules = [_schedule(extraction, task, p) for p in plans]

    def generate(_):
        return [s.copy() for s in schedules]

    return ms.TuneContext(
        mod=extraction.tasks[task.id].dispatched[0],
        target=extraction.target,
        space_generator=ms.space_generator.ScheduleFn(
            generate, sch_rules=[], postprocs=[], mutator_probs={}
        ),
        search_strategy=search_strategy,
        task_name=task.id,
        rand_state=seed,
        num_threads=1,
    )


def _parse_stamp(task, stamp):
    try:
        version, digest, values = stamp.split(":")
        rows, cols, splits, order, cycle, unroll = map(int, values.split(","))
        plan = PanelSchedule(rows, cols, splits, bool(order), bool(cycle), bool(unroll))
    except (ValueError, TypeError, IndexError, AttributeError, KeyError) as err:
        raise ValueError("missing panel trace stamp") from err
    if version != "p1" or task.digest != digest:
        raise ValueError("wrong panel task or version")
    return plan


def checked_trace(ex, task, trace):
    """Validate the entire instruction list before applying a database record."""
    from .history import _trace_value

    try:
        stamp = json.loads(trace[0][-1][1][1])
    except (ValueError, TypeError, IndexError, KeyError) as err:
        raise ValueError("missing panel trace stamp") from err
    plan = _parse_stamp(task, stamp)
    expected = _schedule(ex, task, plan)
    if _trace_value(expected.trace.as_json()) != _trace_value(trace):
        raise ValueError("noncanonical panel trace")
    return plan, expected.mod


def check_candidate(ex, task_id, sch):
    task = _task(ex, task_id)
    plan, expected = checked_trace(ex, task, sch.trace.as_json())
    if not tvm.ir.structural_equal(expected, sch.mod):
        raise ValueError("panel candidate does not match the trace")
    return task, plan


def panel_program(ex, task, original, cpu_ids, *, scheduled=None, plan=None):
    """Replace only the verified complete panel nest with its external ABI."""
    from .panel import lower_panel

    state = ex.assessment.resolution
    resources = ex.study.snapshot.resources
    key = task.kernel.id if task.kernel else None
    if key is None and (not ex.affinity_timing or task.schedule != "identity"):
        raise ValueError("missing panel kernel")
    entry = state.profile.catalog.get(key) if key else None
    expected = group_plan(state, resources, key, cpu_ids)
    if task.schedule == "identity":
        expected = group_plan(state, resources, key, expected.cpu_ids[:1])
    if (
        task.execution != expected
        or task.id != f"{key or 'scalar'}.{task.schedule}.{task.digest[:16]}"
        or (entry is not None and task.kernel.digest != entry.digest)
        or _tir_digest(original) != task.tir
    ):
        raise ValueError("stale scheduled CPU policy or panel")
    if task.schedule == "identity":
        if plan is not None or (
            scheduled is not None and not tvm.ir.structural_equal(scheduled, original)
        ):
            raise ValueError("identity panel requires the original unscheduled contraction")
        if task.options.get("caller_only"):
            return original
        return tvm.IRModule({"main": original["main"].with_cpu_affinity(expected.cpu_ids)})
    if scheduled is None:
        raise ValueError("missing panel program")
    if plan is None:
        b = tir.Schedule(scheduled)
        stamp = str(b.get(b.get_block("flex_packed_dense")).annotations["flex.panel"])
        plan = _parse_stamp(task, stamp)
    if not tvm.ir.structural_equal(_schedule(ex, task, plan).mod, scheduled):
        raise ValueError("stale panel program")
    return tvm.IRModule({"main": lower_panel(original, entry, expected.cpu_ids, plan=plan)})
