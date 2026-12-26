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

"""Join per-session scheduler statistics to checked FLEX dispatch decisions.

Only a selector result supplies latency. Scheduler minima are diagnostic, including
for union contexts, rejected measurements and resumes from a different session.
"""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Mapping, Optional, Tuple

from ..._schema import _Node
from ..model import _Document, VERSION
from ..result import Result
from ..summary import format_summary, _us
from .insights import SearchView, WinningTrial, format_winners
from .report import Coverage, Progress, Report, GraphEstimate


@dataclass(frozen=True)
class Binding(_Node):
    """Expected TuneContext name and the physical branches in this context, in ID order."""

    name: str
    tasks: Tuple[str, ...]

    def _check(self):
        if not self.name or not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("expected a named context with distinct physical tasks")


@dataclass(frozen=True)
class SchedulerRow(_Node):
    """One native task, even when multiple alternatives or sources reference it."""

    id: int
    name: str
    tasks: Tuple[str, ...]
    calls: Tuple[str, ...]
    weight: float
    trials: int
    build_errors: int
    run_errors: int
    best_us: Optional[float]
    flop: float
    done: bool

    @property
    def gops(self):
        """Raw scheduler rate. Scalar work counts follow MetaSchedule's estimator."""
        return None if not self.best_us else self.flop / (self.best_us * 1000)


@dataclass(frozen=True)
class Snapshot(_Document):
    """Portable display state. Use the planner's Report, not this snapshot, to resume."""

    result: Result
    scheduler: Tuple[SchedulerRow, ...]
    source: Mapping[str, str]
    progress: Optional[Progress]
    coverage: Mapping[str, Coverage]
    errors: Mapping[str, Tuple[str, ...]]
    version: int = VERSION
    search_view: Optional[SearchView] = field(default=None, metadata={"omit_none": True})
    graph: Optional[GraphEstimate] = field(default=None, metadata={"omit_none": True})
    winning_trials: Optional[Mapping[str, WinningTrial]] = field(
        default=None, metadata={"omit_none": True}
    )

    def render(self):
        """Render the canonical region summary plus unaggregated native effort."""
        lines = [format_summary(self.result, graph=self.graph)]
        if self.progress:
            lines.append(
                "Search | " + " ".join(f"{k}={v}" for k, v in self.progress.to_dict().items())
            )
        if self.search_view is not None:
            lines.append(self.search_view.render())
        if self.winning_trials:
            lines.append(format_winners(self.winning_trials))
        for key, reasons in sorted(self.errors.items()):
            lines.append(f"Issue {key} | {', '.join(reasons)}")
        for key, value in sorted(self.coverage.items()):
            lines.append(
                f"Coverage {key} | " + " ".join(f"{k}={v}" for k, v in value.to_dict().items())
            )
        lines.append(
            "Source to live | " + " ".join(f"{k}={v}" for k, v in sorted(self.source.items()))
        )
        lines.append(
            "Native session only | id name tasks source_calls weight trials build_errors "
            "run_errors raw_us ops raw_Gop/s done"
        )
        for row in self.scheduler:
            lines.append(
                f"{row.id} {row.name} {','.join(row.tasks)} {','.join(row.calls)} "
                f"{row.weight:g} {row.trials} {row.build_errors} {row.run_errors} "
                f"{_us(row.best_us)} {row.flop:g} {_us(row.gops)} {row.done}"
            )
        return "\n".join(lines)

    def save(self, directory):
        """Atomically replace each read-only projection in an existing output directory."""
        from ..validation.journal import atomic

        for ext, text in (("txt", self.render()), ("json", self.to_json())):
            atomic(Path(directory) / f"flex-live.{ext}", (text + "\n").encode())

    def table(self):
        """Return a Rich renderable. Import terminal support only for presentation."""
        from .display import Table

        return Table(self)


def _scheduler_rows(result, source, bindings, stats):
    tasks = {task.id for task in result.study.tasks}
    calls = {key: set() for key in tasks}
    for variant in result.study.variants:
        for step in variant.steps:
            calls[step.task].update(step.calls)
    if len(bindings) != len(stats):
        raise ValueError("scheduler task count changed")
    for i, (binding, row) in enumerate(zip(bindings, stats)):
        if int(row["id"]) != i or str(row["name"]) != binding.name:
            raise ValueError(f"scheduler binding mismatch at task {i}")
        if not set(binding.tasks) <= tasks:
            raise ValueError(f"unknown FLEX physical task in context {binding.name}")
        mapped = set().union(*(calls[key] for key in binding.tasks))
        sources = tuple(sorted(key for key, live in source.items() if live in mapped))
        ms = float(row["best_latency_ms"])
        yield SchedulerRow(
            i,
            binding.name,
            binding.tasks,
            sources,
            float(row["weight"]),
            int(row["trials"]),
            int(row["build_errors"]),
            int(row["run_errors"]),
            ms * 1000 if isfinite(ms) and 0 < ms < 1e9 else None,
            float(row["flop"]),
            bool(row["done"]),
        )


def capture(evidence, bindings=(), stats=()):
    """Combine the latest verified Report or Result with a native statistics sample.

    Bindings are indexed by scheduler ID. Source lists include all referenced
    branches, even blocked ones. Per-occurrence eligibility stays in the selector.
    """
    if isinstance(evidence, Report):
        result = evidence.selection.result
        source = evidence.selection.source.preserved
        progress, coverage = evidence.progress, evidence.coverage
        errors = dict(evidence.selection.errors)
        errors.update({a.id: a.reasons for a in evidence.ledger.attempts if a.status == "failed"})
    elif isinstance(evidence, Result):
        result = evidence
        source = {key: key for key in result.assignments}
        progress, coverage, errors = None, {}, {}
    else:
        raise TypeError("expected a checked Report or Result")
    rows = tuple(_scheduler_rows(result, source, bindings, stats))
    search = evidence.search_view if isinstance(evidence, Report) else None
    winners = evidence.winning_trials if isinstance(evidence, Report) else None
    return Snapshot(
        result,
        rows,
        source,
        progress,
        coverage,
        errors,
        search_view=search,
        winning_trials=winners,
        graph=evidence.graph if isinstance(evidence, Report) else None,
    )
