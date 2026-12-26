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

"""Build a fixed graph of generated schedules before any timing evidence exists."""

from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Mapping, Tuple

from ..._schema import _Node
from .. import compiler as fc
from ..compiler.build import _build
from ..compiler.extraction import _tir_digest
from ..compiler.routing import Frontier, Option, possible_views, temporary_bytes
from ..eligibility import check_variant
from ..model import VERSION, _Document, _digest
from .generate import Candidate, create


@dataclass(frozen=True)
class GraphStep(_Node):
    """One physical invocation. Source names include any absorbed epilogue."""

    calls: Tuple[str, ...]
    variant: str
    task: str
    rule: str
    program: str
    temporary_bytes: int

    @property
    def id(self):
        return _digest("graph.step", self)


@dataclass(frozen=True)
class GraphCandidate(_Document):
    """A portable, unmeasured graph. No native timing record or cost is implied."""

    design: str
    steps: Tuple[GraphStep, ...]
    copies: Mapping[str, int]
    peak_bytes: int
    version: int = VERSION

    @property
    def id(self):
        return _digest("graph.candidate", self)


class GraphCandidates:
    """Compile explicit combinations from a finite, single-worker per-call space.

    Generate each context once. Take steps from column() or options() in source
    order, pass a complete sequence to plan(), then build the result. Reconstruct
    the same space before reusing a saved GraphCandidate. No MS history is read
    or written. Fixed and trivial controls are whole graphs. Source operations
    outside the generator keep their original, unscheduled program.
    """

    def __init__(self, base, *, config, seed):
        if not base.independent:
            raise ValueError("graph candidates require per_call extraction")
        if (
            base.deployment
            or config.evolutionary
            or any(
                t.execution.threads != 1
                or t.kernel
                or "im2col" in t.options
                or t.schedule not in ("fixed", "identity", "serial")
                for t in base.study.tasks
            )
        ):
            raise ValueError("expected finite scalar graph candidates without placement")
        spaces = create(base, config, seed=seed)
        self.extraction = ex = spaces.extraction
        self.design = _digest("graph.inputs", (ex.source, ex.study, ex.generation))
        self.reports = tuple(context.generate() for context in spaces.contexts)
        self._tasks = {t.id: t for t in ex.study.tasks}
        self._programs = defaultdict(dict)
        for report in self.reports:
            for c in report.candidates:
                self._programs[c.task][c.digest] = c
        for t in ex.study.tasks:
            if t.id in ex.generation.excluded:
                rule = t.schedule if t.schedule in ("fixed", "identity") else "unchanged"
                native = ex.tasks[t.id].dispatched[0]
                self._programs[t.id][t.tir] = Candidate(t.id, rule, t.tir, None, native)

        report = ex.assessment.report
        self._frontier = Frontier(report)
        self._views = possible_views(report, ex.study)
        self._live = ex.source.preserved
        self._variants = {v.id: v for v in ex.study.variants}
        original = {live: name for name, live in self._live.items()}
        self._order = tuple(original[c.id] for c in report.occurrences)
        (region,) = ex.study.regions
        calls = {c.id: c for c in report.occurrences}
        layers = {e.occurrence_id: e for e in ex.assessment.layers}
        self._entries = {}
        sizes = {}
        for variant in ex.study.variants:
            for step in variant.steps:
                names = tuple(original[c] for c in step.calls)
                item = replace(variant, steps=(step,))
                errors = tuple(
                    check_variant(
                        ex.assessment,
                        ex.study.snapshot.resources,
                        region,
                        item,
                        self._tasks,
                        calls,
                        layers,
                    )
                )
                choices = []
                task = self._tasks[step.task]
                if not errors:
                    for c in self._programs[task.id].values():
                        key = (task.id, c.digest)
                        if key not in sizes:
                            sizes[key] = temporary_bytes(ex, task, c.mod)
                        choices.append(
                            GraphStep(names, variant.id, task.id, c.rule, c.digest, sizes[key])
                        )
                self._entries[variant.id, names[0]] = (tuple(choices), errors)
        self._original = original

    def options(self, variant, call):
        """Return the generated schedules at an original source call for this column."""
        key = (variant, call)
        if key not in self._entries:
            raise ValueError(f"{variant} has no step starting at {call}")
        choices, errors = self._entries[key]
        if errors:
            raise ValueError(f"ineligible {variant} at {call}: {errors}")
        return choices

    def column(self, variant, *, fused="serial"):
        """Request the serial schedule everywhere, with an optional fused rule."""
        if variant not in self._variants:
            raise ValueError(f"unknown column {variant}")
        steps = []
        for step in self._variants[variant].steps:
            first = self._original[step.calls[0]]
            choices = self.options(variant, first)
            rule = fused if len(step.calls) > 1 else "serial"
            allowed = (rule,) if rule != "serial" else ("serial", "fixed", "identity", "unchanged")
            pick = [c for c in choices if c.rule in allowed]
            if len(pick) != 1:
                raise ValueError(
                    f"{variant} at {first} requires one schedule for {rule} "
                    f"(fused rule {fused})"
                )
            steps.append(pick[0])
        return tuple(steps)

    def program(self, step):
        """Resolve a generated schedule from its full physical identity."""
        if not step.calls or step not in self.options(step.variant, step.calls[0]):
            raise ValueError("foreign or changed graph candidate")
        return self._programs[step.task][step.program]

    def plan(self, steps):
        """Derive copy payload and peak bytes for one legal, fully specified path."""
        steps = tuple(steps)
        if tuple(c for step in steps for c in step.calls) != self._order:
            raise ValueError("incomplete or overlapping source coverage")
        route = []
        controls = set()
        for step in steps:
            self.program(step)
            controls.add(self._variants[step.variant].control)
            live = tuple(self._live[c] for c in step.calls)
            route.append(
                Option(
                    self._tasks[step.task],
                    step.variant,
                    step.id,
                    Fraction(),
                    0,
                    step.temporary_bytes,
                    live,
                )
            )
        if len(controls) != 1:
            raise ValueError("controls are whole graphs")
        peak, copies = self._frontier.footprint(route, self._views)
        return GraphCandidate(self.design, steps, copies, peak)

    def build(self, plan, *, mod_name="default"):
        """Recheck the original TIR and generated modules before materializing the graph."""
        if plan.design != self.design or self.plan(plan.steps) != plan:
            raise ValueError("stale graph candidate or footprint")
        ex = self.extraction
        programs = {}
        for step in plan.steps:
            task = self._tasks[step.task]
            mod = self.program(step).mod
            if (
                _tir_digest(ex.tasks[task.id].dispatched[0]) != task.tir
                or _tir_digest(mod) != step.program
            ):
                raise ValueError(f"candidate program changed for {task.id}")
            programs[step.id] = mod
        control = self._variants[plan.steps[0].variant].control
        if control == "default":
            return fc.build_default(ex, mod_name=mod_name)
        if control == "trivial":
            return fc.build_trivial(ex, mod_name=mod_name)
        return _build(ex, None, programs, mod_name, preflight=plan)
