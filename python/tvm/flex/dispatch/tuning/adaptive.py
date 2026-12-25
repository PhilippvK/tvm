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

"""Interleave checked LLVM populations with the finite FLEX queue.

The saved plan contains content identifiers and ordered populations, never
executable Python callbacks or model pickles. A continuation regenerates each
population from the native scheduler, using only the verified prior feedback.
Building the selected records only needs the admission checks and native traces.
"""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from types import MappingProxyType

from ..compiler.extraction import _tir_digest
from ..compiler.history import _trace_value
from ..model import _digest
from ..space import Candidate, Outcome
from .evolution import Batch, Draw, trace_issue
from .ledger import Proposal
from .planner import _rounds


def _draw(candidate):
    trace = candidate.sch.trace.as_json()
    return Draw(
        _tir_digest(candidate.sch.mod),
        _digest("budget.trace", _trace_value(trace)),
        trace_issue(trace[0]),
    )


def _feedback(plan, attempts):
    """Check the closed prefix before exposing any labels to a cost model."""
    history = defaultdict(list)
    if len(attempts) != (len(plan.candidates) if plan.search.rounds else 0):
        raise ValueError("unfinished adaptive round")
    for p, a in zip(plan.candidates, attempts):
        if p.id != a.candidate or a.status not in ("failed", "completed"):
            raise ValueError("unfinished or reordered adaptive round")
        if p.rule == "llvm":
            samples = a.observation.trial.samples if a.observation else None
            history[p.task].append((p.id, samples))
    return history


def _extend(plan, batches, history):
    """Append a wave. Preserve every previously paid position and approval."""
    search = plan.search
    rows = {s.context: list(s.outcomes) for s in plan.summaries}
    groups = []
    accepted = {}
    if len(batches) != len(search.streams):
        raise ValueError("missing adaptive context")
    for stream, batch in zip(search.streams, batches):
        evidence = history[stream.task]
        if (
            batch.task != stream.task
            or batch.feedback != _digest("llvm.feedback", tuple(evidence))
            or batch.trained > sum(samples is not None for _, samples in evidence)
            or (batch.learned and batch.trained < search.warmup)
        ):
            raise ValueError("stale LLVM batch or training feedback")
        candidates = []
        previous = rows[stream.context]
        seen = {
            r.digest: i
            for i, r in enumerate(previous)
            if r.task == stream.task and not r.rejection and r.duplicate_of is None
        }
        for i, draw in enumerate(batch.draws):
            duplicate = None if draw.rejection else seen.get(draw.digest)
            if not draw.rejection and duplicate is None:
                p = Proposal(
                    stream.task,
                    stream.context,
                    "llvm",
                    "native",
                    None,
                    False,
                    draw.digest,
                    draw.trace,
                )
                candidates.append(p)
                accepted[stream.task, i] = p
                seen[draw.digest] = len(previous)
            previous.append(
                Outcome(
                    stream.task,
                    "llvm",
                    "native",
                    None,
                    False,
                    draw.digest,
                    duplicate,
                    draw.rejection,
                )
            )
        groups.append(candidates)

    if not search.rounds:
        # Keep the existing per-task priority order. One proposal per stream
        # and per finite task competes in each pass through the first wave.
        by_task = defaultdict(list)
        for p in plan.candidates:
            by_task[p.task].append(p)
        groups.extend(by_task.values())
        prefix = ()
    else:
        prefix = plan.candidates
    extension = replace(
        plan,
        search=replace(search, rounds=search.rounds + (batches,)),
        candidates=prefix + tuple(_rounds(groups)),
        summaries=tuple(replace(s, outcomes=rows[s.context]) for s in plan.summaries),
    )
    return extension, accepted


def _bind(base, plan, candidates):
    approved = {(p.task, p.trace): p.digest for p in plan.candidates if p.rule == "llvm"}
    if len(approved) != sum(p.rule == "llvm" for p in plan.candidates):
        raise ValueError("conflicting LLVM trace identities")
    extraction = replace(base.extraction, llvm_admissions=MappingProxyType(approved))
    return replace(
        base,
        plan=plan,
        spaces=replace(base.spaces, extraction=extraction),
        candidates=MappingProxyType(candidates),
    )


def project(base, previous):
    """Reconstruct the exact admission manifest without running the optimizer.

    Use Planner.resume to verify all native observations before asking for
    new proposals. No executable schedules come from these projections.
    """
    plan = base.plan
    if not plan.search or plan.search.rounds or not previous.plan.search:
        raise ValueError("expected an initial LLVM plan and an adaptive checkpoint")
    saved = previous.plan
    if (
        saved.manifest != plan.manifest
        or saved.study_digest != plan.study_digest
        or saved.budget != plan.budget
        or saved.baseline != plan.baseline
        or replace(saved.search, rounds=()) != plan.search
    ):
        raise ValueError("stale LLVM study, target, compiler or search settings")
    attempts = previous.ledger.attempts
    for batches in previous.plan.search.rounds:
        size = len(plan.candidates) if plan.search.rounds else 0
        if size >= plan.budget:
            raise ValueError("adaptive round exceeds the paid budget")
        history = _feedback(plan, attempts[:size])
        plan, _ = _extend(plan, batches, history)
    if plan != previous.plan:
        raise ValueError("stale adaptive plan or changed proposal order")
    if attempts and not plan.search.rounds:
        raise ValueError("paid LLVM study without admission evidence")
    projected = _bind(base, plan, dict(base.candidates))
    projected.validate(previous.ledger)
    return projected


class Engine:
    """One deterministic stream per ordinary task. Each batch spans a paid prefix."""

    def __init__(self, base):
        if not base.plan.search or base.plan.search.rounds:
            raise ValueError("start an adaptive engine with a fresh plan")
        self.base = base
        self.stack = ExitStack()
        self.optimizers = {}
        self.accepted = {}
        self.current = base.plan.id

    def _optimizer(self, stream):
        from .llvm import Native

        if stream.task not in self.optimizers:
            self.optimizers[stream.task] = self.stack.enter_context(Native(self.base, stream))
        return self.optimizers[stream.task]

    def advance(self, planner, ledger):
        """Close a checked wave and install the next population before any submission."""
        if planner.plan.id != self.current:
            raise ValueError("stale adaptive engine")
        planner.validate(ledger)
        if self.exhausted:
            raise ValueError("all LLVM streams exhausted")
        if len(ledger.attempts) >= planner.plan.budget:
            raise ValueError("adaptive budget exhausted")
        history = _feedback(planner.plan, ledger.attempts)
        batches = []
        new = {}
        for stream in planner.plan.search.streams:
            native = self._optimizer(stream)
            owner = stream.task
            entries = history[owner]
            if native.pending is not None:
                labels = dict(entries)
                samples = {
                    i: labels[p.id]
                    for (task, i), p in self.accepted.items()
                    if task == owner and labels[p.id] is not None
                }
                native.tell(samples)
            population = native.ask()
            draws = tuple(_draw(c) for c in population)
            batches.append(
                Batch(
                    owner,
                    native.trained,
                    native.learned,
                    _digest("llvm.feedback", tuple(entries)),
                    draws,
                )
            )
            new.update({(owner, i): c for i, c in enumerate(population)})

        plan, self.accepted = _extend(planner.plan, tuple(batches), history)
        candidates = dict(planner.candidates)
        for key, p in self.accepted.items():
            sch = new[key].sch
            candidates[p.id] = Candidate(p.task, p.rule, p.digest, sch.trace, sch.mod)
        self.current = plan.id
        return _bind(planner, plan, candidates), replace(ledger, plan=plan.id)

    def recover(self, previous, *, database):
        """Verify native evidence, then reproduce all prior asks before continuation."""
        projected = project(self.base, previous)
        projected.resume(previous, database=database)
        planner = self.base
        for expected in previous.plan.search.rounds:
            size = len(planner.plan.candidates) if planner.plan.search.rounds else 0
            closed = replace(
                previous.ledger, plan=planner.plan.id, attempts=previous.ledger.attempts[:size]
            )
            planner, _ = self.advance(planner, closed)
            if planner.plan.search.rounds[-1] != expected:
                raise ValueError("could not reproduce the ordered LLVM proposals")
        if planner.plan != previous.plan:
            raise ValueError("inconsistent regenerated plan")
        return planner

    @property
    def exhausted(self):
        return bool(self.optimizers) and all(n.exhausted for n in self.optimizers.values())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)
