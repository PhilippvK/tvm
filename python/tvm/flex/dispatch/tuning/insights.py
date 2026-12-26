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

"""Explain the sampling effort separately from FLEX's complete assignment."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from typing import Optional, Tuple

from ..._schema import _Node
from ..selection import _estimate, _row, _winner
from ..summary import _us


def marginal_us(result, removed):
    """Re-price a serial selection with a subset of its valid observations.

    Removing records cannot turn disabled or blocked rows into eligible ones.
    Preserve the original eligibility and re-rank *all* previously priced
    alternatives. This keeps multi-step variants, controls, explicit charges,
    repeated sites and other trials of the same physical task in play.
    """
    if result.estimate.total_us is None:
        return None
    if not any(item.record in removed for item in result.assignments.values()):
        return 0.0
    tasks = {task.id: task for task in result.study.tasks}
    by_task = defaultdict(list)
    for record in result.trials:
        if record.id not in removed:
            by_task[record.trial.task].append(record)
    variants = {v.id: v for v in result.study.variants}
    costs, winners = {}, {}
    for region in result.regions:
        available = []
        for row in region.candidates:
            if row.cost_us is None:
                continue
            variant = variants[row.id]
            _, costs[row.id] = _row(variant, tasks, by_task, [], result.controls)
            available.append(variant)
        winner, _ = _winner(available, costs)
        if winner:
            winners[region.id] = winner.id
    alternative = _estimate(result.study, winners, costs)
    if alternative.total_us is None:
        return None
    return float(Fraction(str(alternative.total_us)) - Fraction(str(result.estimate.total_us)))


@dataclass(frozen=True)
class Effort(_Node):
    """Cumulative worker time and the additional cost of removing this evidence."""

    wall_us: Optional[float]
    marginal_us: Optional[float]
    break_even: Optional[int]


def _effort(result, attempts):
    gain = marginal_us(result, {a.id for a in attempts})
    wall = None if any(a.wall_us is None for a in attempts) else sum(a.wall_us for a in attempts)
    count = None
    if gain and gain > 0 and wall is not None:
        count = ceil(Fraction(str(wall)) / Fraction(str(gain)))
    return Effort(wall, gain, count)


@dataclass(frozen=True)
class Branch(Effort):
    """The finite queue and LLVM optimizer can share a physical task."""

    context: str
    task: str
    strategy: str
    phase: str
    seed: Optional[int]
    batches: int
    trained: Optional[int]
    generated: int
    duplicates: int
    rejected: int
    admitted: int
    submitted: int
    failed: int
    checked: int
    best_us: Optional[float]


@dataclass(frozen=True)
class SearchView(_Node):
    """All stages of the current study, including trials before a restart."""

    branches: Tuple[Branch, ...]
    warmup: int
    last_trial: Optional[Effort]
    last_id: Optional[str]

    def render(self):
        lines = [
            "Adaptive search | generated includes duplicates and rejections. "
            f"Labels at last ask, warmup={self.warmup}.",
            "Context task strategy phase seed batches labels generated duplicates rejected "
            "admitted paid failed checked raw_best_us worker_us saved_us Break-even",
        ]
        if any(b.phase == "planned" for b in self.branches):
            lines.append("Initial queue only. LLVM populations start with live tuning.")
        for b in self.branches:
            lines.append(
                f"  {b.context} {b.task} {b.strategy} {b.phase} {b.seed or '-'} {b.batches} "
                f"{b.trained if b.trained is not None else '-'} {b.generated} {b.duplicates} "
                f"{b.rejected} {b.admitted} {b.submitted} {b.failed} {b.checked} "
                f"{_us(b.best_us)} {_us(b.wall_us)} {_us(b.marginal_us)} "
                f"{b.break_even if b.break_even is not None else '-'}"
            )
        lines.append(
            "Savings reselect the complete graph without each branch. Do not sum. "
            "Break-even counts graph calls for paid worker time only."
        )
        if self.last_trial:
            e = self.last_trial
            lines.append(
                f"Last closed slot {self.last_id} | worker_us={_us(e.wall_us)} "
                f"saved_us={_us(e.marginal_us)} "
                f"break_even={e.break_even if e.break_even is not None else '-'}"
            )
        return "\n".join(lines)


def _branch(item):
    return item.task, "llvm" if item.rule == "llvm" else "finite"


def explain(plan, ledger, result):
    """Derive the display from the checkpoint. Never query a model or a database."""
    search = plan.search
    if search is None:
        return None
    groups = defaultdict(list)
    for summary in plan.summaries:
        for outcome in summary.outcomes:
            groups[_branch(outcome)].append(outcome)
    seeds, batches = {}, defaultdict(list)
    for stream in search.streams:
        seeds[stream.task] = stream.seed
        groups.setdefault((stream.task, "llvm"), [])
    for wave in search.rounds:
        for batch in wave:
            batches[batch.task].append(batch)
    by_id = {p.id: _branch(p) for p in plan.candidates}
    admitted = Counter(by_id.values())
    paid = defaultdict(list)
    last = None
    for attempt in ledger.attempts:
        paid[by_id[attempt.candidate]].append(attempt)
        if attempt.status in ("failed", "completed"):
            last = attempt
    checked = {r.id: r.mean_us for r in result.trials if not r.reasons}
    branches = []
    for key, outcomes in sorted(groups.items()):
        task, strategy = key
        attempts = paid[key]
        prices = [checked[a.id] for a in attempts if a.id in checked]
        phase, seed, labels, count = "fixed", None, None, 0
        if strategy == "llvm":
            phase, seed, labels = "planned", seeds[task], 0
            if batches[task]:
                batch = batches[task][-1]
                labels = batch.trained
                count = sum(bool(b.draws) for b in batches[task])
                phase = "xgb" if batch.learned else "warmup"
                if not batch.draws:
                    phase = "exhausted"
        effort = _effort(result, attempts)
        branches.append(
            Branch(
                wall_us=effort.wall_us,
                marginal_us=effort.marginal_us,
                break_even=effort.break_even,
                context=plan.manifest.for_task(task).id,
                task=task,
                strategy=strategy,
                phase=phase,
                seed=seed,
                batches=count,
                trained=labels,
                generated=len(outcomes),
                duplicates=sum(o.duplicate_of is not None for o in outcomes),
                rejected=sum(o.rejection is not None for o in outcomes),
                admitted=admitted[key],
                submitted=len(attempts),
                failed=sum(a.status == "failed" for a in attempts),
                checked=len(prices),
                best_us=min(prices, default=None),
            )
        )
    return SearchView(
        tuple(branches),
        search.warmup,
        _effort(result, [last]) if last else None,
        last.id if last else None,
    )


@dataclass(frozen=True)
class WinningTrial(_Node):
    """Trace a chosen physical record back to its paid slot and proposal source."""

    task: str
    slot: int
    rule: str
    phase: str
    batch: Optional[int]

    @property
    def label(self):
        return f"#{self.slot} {self.rule if self.phase == 'finite' else self.phase}"


def winning_trials(plan, ledger, result, graph=None):
    if not plan.search:
        return None
    picks = graph.calls if graph else result.assignments
    selected = {v.record for v in picks.values() if v.record}
    proposals = {p.id: p for p in plan.candidates}
    origins = {}
    for number, wave in enumerate(plan.search.rounds, 1):
        for batch in wave:
            for draw in batch.draws:
                if not draw.rejection:
                    # Later populations may draw the same trace again. Only the
                    # first candidate for each program can consume a slot.
                    origins.setdefault(
                        (batch.task, draw.trace), (number, "xgb" if batch.learned else "warmup")
                    )
    winners = {}
    for slot, attempt in enumerate(ledger.attempts, 1):
        if attempt.id not in selected:
            continue
        p = proposals[attempt.candidate]
        batch, phase = None, "finite"
        if p.rule == "llvm":
            if (p.task, p.trace) not in origins:
                raise ValueError("missing LLVM proposal source")
            batch, phase = origins[p.task, p.trace]
        winners[attempt.id] = WinningTrial(p.task, slot, p.rule, phase, batch)
    return winners


def format_winners(winners):
    lines = ["Winning trials | paid slot task rule phase batch record"]
    for key, trial in sorted(winners.items(), key=lambda entry: entry[1].slot):
        lines.append(
            f"  #{trial.slot} {trial.task} {trial.rule} {trial.phase} {trial.batch or '-'} {key}"
        )
    return "\n".join(lines)
