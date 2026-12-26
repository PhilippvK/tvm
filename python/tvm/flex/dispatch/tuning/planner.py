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

"""Plan a serial search without launching a builder, runner or search strategy."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import zip_longest
import math
from types import MappingProxyType
from typing import Mapping

from tvm import meta_schedule as ms

from .. import compiler as fc, space
from ..compiler.history import _read, _resolve, _trace_value
from ..model import _digest
from .evolution import policy
from .ledger import Accounting, Plan, Proposal, check_limits


def _rounds(groups):
    for row in zip_longest(*groups):
        yield from (item for item in row if item is not None)


def _tasks(ex, available, baseline):
    # Reuse the same eligibility checks as selection. Keep the task of a shared
    # step if it occurs in at least one complete, searchable alternative.
    decisions = _resolve(ex, (), None, baseline)[0].result.regions
    regions = []
    for region in decisions:
        variants = []
        for row in sorted(region.candidates, key=lambda r: r.id):
            tasks = [s.task for s in row.steps]
            if row.status == "unmeasured":
                if ex.independent:
                    # Per-call columns may mix even if another step has no generator.
                    variants.append([t for t in tasks if t in available])
                elif all(t in available for t in tasks):
                    variants.append(tasks)
        regions.append(tuple(dict.fromkeys(_rounds(variants))))
    return tuple(dict.fromkeys(_rounds(regions)))


def _priority(seed, candidate):
    # IDs intentionally differ across partitions. Use only visible scheduling
    # choices to compare equally seeded separate and union contexts.
    c = candidate
    return _digest("budget.order", (seed, c.rule, c.order, c.factor, c.unroll))


def price_columns(base, prices):
    """Use the same physical conversion and placement costs in columns and mixed paths."""
    from ..compiler.routing import column_switches

    if prices is None or prices.affinity:
        return base
    tasks = {task.id: task for task in base.study.tasks}
    variants = []
    for variant in base.study.variants:
        charges = tuple(
            replace(c, us=prices.conversions[c.id])
            if c.kind == "conversion" and c.id in prices.conversions
            else c
            for c in variant.charges
            if c.kind != "switch"
        )
        charges += tuple(column_switches(variant.steps, tasks, prices))
        variants.append(replace(variant, charges=charges))
    return replace(base, study=replace(base.study, variants=variants))


def create(
    base,
    *,
    budget,
    seed,
    config=space.Config(),
    baseline="both",
    conversion_us=None,
    switch_us=None,
    workspace_bytes=None,
):
    """Build the same finite task queue at any budget, with one cap across contexts.

    For per_call extraction the graph prices have the same meaning as in
    select_graph. Missing prices never authorize a free transition.
    """
    from ..compiler.graph import _prices

    prices = None
    if base.independent:
        prices = _prices(base, conversion_us, switch_us, workspace_bytes, None)
    elif any(x is not None for x in (conversion_us, switch_us, workspace_bytes)):
        raise ValueError("graph prices require per_call extraction")
    check_limits(budget, baseline)
    spaces = space.create(price_columns(base, prices), config, seed=seed)
    ex = spaces.extraction
    summaries = []
    candidates = {}
    by_task = defaultdict(list)
    for context in spaces.contexts:
        report = context.generate()
        summaries.append(report.summary)
        valid = {(c.task, c.digest): c for c in report.candidates}
        for outcome in report.summary.outcomes:
            if outcome.rejection or outcome.duplicate_of is not None:
                continue
            c = valid[outcome.task, outcome.digest]
            proposal = Proposal(
                c.task,
                context.id,
                c.rule,
                outcome.order,
                outcome.factor,
                outcome.unroll,
                c.digest,
                _digest("budget.trace", _trace_value(c.trace.as_json())),
            )
            candidates[proposal.id] = c
            by_task[c.task].append(proposal)
    ordered = _tasks(ex, by_task, baseline)
    queue = tuple(_rounds([sorted(by_task[t], key=lambda c: _priority(seed, c)) for t in ordered]))
    plan = Plan(
        _digest("budget.study", ex.study),
        spaces.manifest,
        budget,
        baseline,
        queue,
        summaries,
        search=policy(ex, queue),
        prices=prices,
    )
    return Planner(plan, spaces, MappingProxyType({c.id: candidates[c.id] for c in queue}))


@dataclass(frozen=True)
class Planner(Accounting):
    """Executable schedules remain process-local. Only data crosses the restart boundary."""

    spaces: space.Spaces
    candidates: Mapping[str, space.Candidate]

    @property
    def extraction(self):
        return self.spaces.extraction

    def resume(self, report, *, database=None, updated=None):
        """Verify saved accounting, assignments and pending work against this study."""
        if self.plan != report.plan:
            raise ValueError("stale plan or allocation policy")
        current = self.report(report.ledger, database=database, observations=report.external)
        if current != report:
            raise ValueError("stale accounting or native history")
        previous = report.ledger
        if updated is None or updated == previous:
            return previous
        self.validate(updated)
        # A serial ledger has at most one unfinished attempt at the end.
        # Its identity and, once known, build cost cannot change on restart.
        active = previous.active
        fixed = previous.attempts[:-1] if active else previous.attempts
        if updated.attempts[: len(fixed)] != fixed or len(updated.attempts) < len(
            previous.attempts
        ):
            raise ValueError("ledger would replace or drop existing submissions")
        if active:
            following = updated.attempts[len(fixed)]
            if following.id != active.id or (
                active.built and (not following.built or following.compile_us != active.compile_us)
            ):
                raise ValueError("ledger would replace an active submission")
        self.report(updated, database=database, observations=report.external)
        return updated

    def observe(self, ledger, database, *, run_secs, correct, launch_ok, timestamp=None):
        """Write one explicit observation to the caller's native database.

        The caller supplies repeats in seconds and independent correctness evidence.
        Planning and replay never call this method.
        """
        attempt = self._active(ledger, "built")
        c = self.candidates[attempt.candidate]
        mod = self.spaces.for_task(c.task).context.mod
        repeats = list(run_secs)
        if not repeats or any(
            type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in repeats
        ):
            raise ValueError("expected finite nonnegative run_secs")
        if timestamp is not None and (
            type(timestamp) not in (int, float) or not math.isfinite(timestamp)
        ):
            raise ValueError("expected a finite timestamp")
        if type(correct) is not bool or type(launch_ok) is not bool:
            raise ValueError("expected Boolean correctness and launch evidence")
        record = ms.database.TuningRecord(
            c.trace,
            database.commit_workload(mod),
            [float(n) for n in repeats],
            self.extraction.target,
            ms.arg_info.ArgInfo.from_prim_func(mod["main"]),
            timestamp=None if timestamp is None else float(timestamp),
        )
        database.commit_tuning_record(record)
        return fc.observe(
            self.extraction,
            c.task,
            record,
            trial_id=attempt.id,
            correct=correct,
            launch_ok=launch_ok,
        )

    def _matching(self, attempt, observation, selection, rows):
        expected = self._index[attempt.candidate]
        if observation.id != attempt.id or observation.trial.task != expected.task:
            return False
        row = rows.get(observation.native)
        return (
            selection.scheduled.get(attempt.id) == expected.digest
            and row is not None
            and _digest("budget.trace", _trace_value(row.trace)) == expected.trace
        )

    def complete(self, ledger, observation, *, database, run_us, wall_us=None):
        """Finish a paid attempt, accepting only the admitted trace and native workload."""
        attempt = self._active(ledger, "built")
        selection, _ = _resolve(self.extraction, [observation], database, self.plan.baseline)
        reasons = selection.errors.get(observation.id, ())
        if not reasons:
            rows, _ = _read(database, [observation])
            if not self._matching(attempt, observation, selection, rows):
                reasons = ("candidate",)
        return self._update(
            ledger,
            status="failed" if reasons else "completed",
            observation=None if reasons else observation,
            reasons=reasons,
            run_us=run_us,
            wall_us=wall_us,
        )

    def report(self, ledger=None, *, database=None, observations=()):
        """Join external history and paid evidence once and account for all rejections."""
        from .report import describe, graph_estimate

        ledger = self.start() if ledger is None else ledger
        self.validate(ledger)
        completed = [a for a in ledger.attempts if a.observation is not None]
        extra = tuple(observations)
        if set(o.id for o in extra).intersection(a.id for a in ledger.attempts):
            raise ValueError("external observations overlap paid attempts")
        evidence = tuple(a.observation for a in completed)
        selection, programs = _resolve(
            self.extraction, extra + evidence, database, self.plan.baseline
        )
        if completed:
            rows, _ = _read(database, evidence)
            if not all(self._matching(a, a.observation, selection, rows) for a in completed):
                raise ValueError("saved attempt evidence disagrees with native history")
        graph, _ = graph_estimate(self.extraction, selection, programs, self.plan.prices)
        return describe(self.plan, ledger, selection, self.pending(ledger), graph=graph)
