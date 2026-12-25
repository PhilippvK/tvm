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

"""Display budget consumption independently from selected region contributions."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

from ..._schema import _Node
from ..compiler import Selection
from ..model import _Document, VERSION
from ..summary import format_summary
from .insights import SearchView, explain, format_winners, winning_trials
from .ledger import Ledger, Plan


@dataclass(frozen=True)
class Progress(_Node):
    budget: int
    generated: int
    duplicates: int
    rejected: int
    eligible: int
    planned: int
    submitted: int
    built: int
    completed: int
    failed: int
    retried: int
    repeated: int
    remaining: int
    compile_us: float
    run_us: float
    wall_us: Optional[float]


@dataclass(frozen=True)
class Coverage(_Node):
    """Measured evidence can include previous observations outside the current budget."""

    context: str
    candidates: int
    planned: int
    submitted: int
    completed: int
    observed: int


@dataclass(frozen=True)
class Report(_Document):
    """A portable, fully attributed record of one planning or replay operation."""

    plan: Plan
    ledger: Ledger
    progress: Progress
    coverage: Mapping[str, Coverage]
    pending: Tuple[str, ...]
    selection: Selection
    version: int = VERSION
    search_view: Optional[SearchView] = field(default=None, metadata={"omit_none": True})

    @property
    def winning_trials(self):
        """Paid winners by record ID. Controls and pre-existing history have no slot."""
        return winning_trials(self.plan, self.ledger, self.selection.result)

    @property
    def external(self):
        """Return the prior evidence independently from the current attempt ledger."""
        paid = {a.id for a in self.ledger.attempts}
        return tuple(o for o in self.selection.observations if o.id not in paid)

    def render(self):
        p = self.progress
        wall = "?" if p.wall_us is None else f"{p.wall_us:g}"
        lines = [
            f"Trial budget | cap={p.budget} planned={p.planned} submitted={p.submitted} remaining={p.remaining}",
            f"Attempts | built={p.built} failed={p.failed} completed={p.completed} retried={p.retried} repeated={p.repeated}",
            f"Generation | contexts={len(self.plan.manifest.contexts)} unique={p.generated} eligible={p.eligible} "
            f"duplicates={p.duplicates} rejected={p.rejected}",
            f"Attempt effort (us) | compile={p.compile_us:g} run={p.run_us:g} wall={wall}",
            format_summary(self.selection.result),
            "Search coverage | task context candidates planned submitted completed observed",
        ]
        for name, c in sorted(self.coverage.items()):
            lines.append(
                f"  {name} {c.context} {c.candidates} {c.planned} {c.submitted} {c.completed} {c.observed}"
            )
        if self.search_view is not None:
            lines.append(self.search_view.render())
            winners = self.winning_trials
            if winners:
                lines.append(format_winners(winners))
        for task, reason in sorted(self.plan.manifest.excluded.items()):
            lines.append(f"Excluded {task} | {reason}")
        for summary in self.plan.summaries:
            for outcome in summary.outcomes:
                if outcome.rejection:
                    lines.append(f"Rejected {outcome.task} {outcome.rule} | {outcome.rejection}")
        for item in self.ledger.attempts:
            if item.status != "completed":
                lines.append(f"Attempt {item.id} {item.status} | {', '.join(item.reasons)}")
        for key, reasons in sorted(self.selection.errors.items()):
            lines.append(f"History {key} | {', '.join(reasons)}")
        return "\n".join(lines)


def describe(plan, ledger, selection, pending):
    proposals = {c.id: c for c in plan.candidates}
    attempts = ledger.attempts
    latest = {}
    retried = repeated = 0
    submitted = Counter()
    completed = Counter()
    for attempt in attempts:
        task = proposals[attempt.candidate].task
        submitted[task] += 1
        completed[task] += int(attempt.status == "completed")
        previous = latest.get(attempt.candidate)
        if previous:
            retried += int(previous.status == "failed")
            repeated += int(previous.status == "completed")
        latest[attempt.candidate] = attempt
    observed = Counter(row.trial.task for row in selection.result.trials if not row.reasons)
    candidates = Counter(c.task for c in plan.candidates)
    planned = submitted + Counter(c.task for c in pending)
    coverage = {
        t: Coverage(g.id, candidates[t], planned[t], submitted[t], completed[t], observed[t])
        for g in plan.manifest.contexts
        for t in g.tasks
    }
    outcomes = [o for s in plan.summaries for o in s.outcomes]
    rejected = sum(o.rejection is not None for o in outcomes)
    duplicates = sum(o.duplicate_of is not None for o in outcomes)
    progress = Progress(
        budget=plan.budget,
        generated=len(outcomes) - duplicates - rejected,
        duplicates=duplicates,
        rejected=rejected,
        eligible=len(proposals),
        planned=len(attempts) + len(pending),
        submitted=len(attempts),
        built=sum(a.built for a in attempts),
        completed=sum(completed.values()),
        failed=sum(a.status == "failed" for a in attempts),
        retried=retried,
        repeated=repeated,
        remaining=plan.budget - len(attempts),
        compile_us=sum(a.compile_us for a in attempts),
        run_us=sum(a.run_us for a in attempts),
        wall_us=None
        if any(a.wall_us is None for a in attempts)
        else sum(a.wall_us for a in attempts),
    )
    return Report(
        plan,
        ledger,
        progress,
        coverage,
        tuple(p.id for p in pending),
        selection,
        search_view=explain(plan, ledger, selection.result),
    )
