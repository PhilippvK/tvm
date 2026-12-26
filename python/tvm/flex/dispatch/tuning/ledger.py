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

"""Persistent, serial attempt accounting for a bounded FLEX study."""

from dataclasses import dataclass, field, replace
from functools import cached_property
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import Optional, Tuple

from ..._schema import _Node
from ..compiler import Observation
from ..compiler.routing import Prices
from ..model import CONTROLS, VERSION, _Document, _digest, _required, _unique
from ..space import Manifest, Summary
from .evolution import Search, population_limit


def check_limits(budget, baseline):
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if baseline not in (*CONTROLS, "both"):
        raise ValueError("invalid baseline")


@dataclass(frozen=True)
class Proposal(_Node):
    """One trace in a prepared task, before any submission."""

    task: str
    context: str
    rule: str
    order: str
    factor: Optional[int]
    unroll: bool
    digest: str
    trace: str

    @cached_property
    def id(self):
        return _digest("budget.candidate", self)


@dataclass(frozen=True)
class Plan(_Document):
    """Deterministic queue, including the choices beyond the initial cap."""

    study_digest: str
    manifest: Manifest
    budget: int
    baseline: str
    candidates: Tuple[Proposal, ...]
    summaries: Tuple[Summary, ...]
    version: int = VERSION
    search: Optional[Search] = field(default=None, metadata={"omit_none": True})
    prices: Optional[Prices] = field(default=None, metadata={"omit_none": True})

    def _check(self):
        super()._check()
        check_limits(self.budget, self.baseline)
        if self.manifest.config.evolutionary != (self.search is not None):
            raise ValueError("missing or unexpected LLVM search description")
        if self.search and len(self.search.rounds) > population_limit(self.budget) + 1:
            raise ValueError("excessive LLVM populations")
        if not (self.search and self.search.rounds) and any(
            c.rule == "llvm" for c in self.candidates
        ):
            raise ValueError("LLVM proposal without admission")
        _unique((c.id for c in self.candidates), "candidate")
        if tuple(s.context for s in self.summaries) != tuple(g.id for g in self.manifest.contexts):
            raise ValueError("context summary mismatch")
        if any(self.manifest.for_task(c.task).id != c.context for c in self.candidates):
            raise ValueError("foreign candidate context")

    @cached_property
    def id(self):
        return _digest("budget.plan", self)

    @property
    def initial(self):
        return self.candidates[: self.budget]


@dataclass(frozen=True)
class Attempt(_Node):
    """A submission consumes budget immediately, including unsuccessful builds."""

    id: str
    candidate: str
    number: int
    status: str = "submitted"
    built: bool = False
    reasons: Tuple[str, ...] = ()
    observation: Optional[Observation] = None
    compile_us: float = 0
    run_us: float = 0
    wall_us: Optional[float] = None

    def _check(self):
        _required(self, "id", "candidate")
        if self.number < 1 or self.status not in ("submitted", "built", "failed", "completed"):
            raise ValueError("invalid attempt")
        if min(self.compile_us, self.run_us, self.wall_us or 0) < 0:
            raise ValueError("negative effort")
        if bool(self.reasons) != (self.status == "failed") or any(
            not r.strip() for r in self.reasons
        ):
            raise ValueError("failed attempt needs a reason")
        if self.status != "failed" and self.built != (self.status in ("built", "completed")):
            raise ValueError("inconsistent build status")
        if not self.built and self.run_us:
            raise ValueError("run effort requires a successful build")
        if self.status in ("submitted", "built") and (self.run_us or self.wall_us is not None):
            raise ValueError("unfinished attempt has terminal timing")
        if self.status == "submitted" and self.compile_us:
            raise ValueError("unbuilt submission has compile effort")
        if (self.observation is not None) != (self.status == "completed"):
            raise ValueError("completed attempt needs matching evidence")
        if self.observation is not None and self.observation.id != self.id:
            raise ValueError("observation and attempt IDs differ")


@dataclass(frozen=True)
class Ledger(_Document):
    """An interrupted submission remains active until explicitly resolved."""

    plan: str
    attempts: Tuple[Attempt, ...] = ()
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "plan")
        _unique((a.id for a in self.attempts), "attempt ID")
        if any(a.status in ("submitted", "built") for a in self.attempts[:-1]):
            raise ValueError("only the last attempt may be active")

    @property
    def active(self):
        if self.attempts and self.attempts[-1].status in ("submitted", "built"):
            return self.attempts[-1]
        return None

    def save(self, path):
        """Atomically replace a caller-owned checkpoint, keeping the previous file on failure."""
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                out.write((self.to_json() + "\n").encode())
                out.flush()
                os.fsync(out.fileno())
                out.close()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        return cls.from_json(Path(path).read_text())


def _identity(plan, candidate, number):
    return "attempt." + _digest("budget.attempt", (plan.study_digest, candidate, number))


@dataclass(frozen=True)
class Accounting:
    """Single-writer transitions. Validate the entire prefix before using saved state."""

    plan: Plan

    @cached_property
    def _index(self):
        return MappingProxyType({c.id: c for c in self.plan.candidates})

    def start(self):
        return Ledger(self.plan.id)

    def validate(self, ledger):
        """Validate order, candidate identity and every resubmission ordinal."""
        if ledger.plan != self.plan.id:
            raise ValueError("ledger belongs to another plan")
        if len(ledger.attempts) > self.plan.budget:
            raise ValueError("trial budget exceeded")
        if self.plan.search and ledger.attempts:
            if not self.plan.search.rounds:
                raise ValueError("submission before LLVM admission")
            if any(a.number != 1 for a in ledger.attempts):
                raise ValueError("adaptive search cannot repeat paid candidates")
        counts = {}
        for attempt in ledger.attempts:
            key = attempt.candidate
            if key not in counts:
                if (
                    len(counts) >= len(self.plan.candidates)
                    or self.plan.candidates[len(counts)].id != key
                ):
                    raise ValueError("candidate out of order or unknown")
            counts[key] = counts.get(key, 0) + 1
            if counts[key] != attempt.number or attempt.id != _identity(
                self.plan, key, attempt.number
            ):
                raise ValueError("invalid attempt identity or ordinal")
            if attempt.observation:
                proposal = self._index[key]
                trial = attempt.observation.trial
                if trial.context != proposal.context or trial.task != proposal.task:
                    raise ValueError("evidence belongs to another candidate")
        return len(counts)

    def pending(self, ledger):
        """Return as-yet unsubmitted candidates affordable with the remaining budget."""
        index = self.validate(ledger)
        remaining = self.plan.budget - len(ledger.attempts)
        return self.plan.candidates[index : index + remaining]

    def submit(self, ledger, *, repeat=None):
        """Charge one attempt. Finite plans can spend another slot to repeat a trial."""
        if self.plan.search:
            if not self.plan.search.rounds:
                raise ValueError("submission before LLVM admission")
            if repeat is not None:
                raise ValueError("adaptive search cannot repeat paid candidates")
        pending = self.pending(ledger)
        if ledger.active:
            raise ValueError("resolve the active attempt first")
        if len(ledger.attempts) >= self.plan.budget:
            raise ValueError("trial budget exhausted")
        if repeat is None:
            if not pending:
                raise ValueError("candidate queue exhausted")
            candidate, number = pending[0].id, 1
        else:
            previous = next((a for a in ledger.attempts if a.id == repeat), None)
            if previous is None or any(
                a.candidate == previous.candidate and a.number > previous.number
                for a in ledger.attempts
            ):
                raise ValueError("repeat requires the latest attempt for this candidate")
            candidate, number = previous.candidate, previous.number + 1
        item = Attempt(_identity(self.plan, candidate, number), candidate, number)
        return replace(ledger, attempts=ledger.attempts + (item,))

    def _active(self, ledger, status=None):
        self.validate(ledger)
        item = ledger.active
        if not item or (status and item.status != status):
            raise ValueError(f"expected an active {status or 'unresolved'} attempt")
        return item

    def _update(self, ledger, **changes):
        item = replace(ledger.active, **changes)
        return replace(ledger, attempts=ledger.attempts[:-1] + (item,))

    def built(self, ledger, *, compile_us):
        self._active(ledger, "submitted")
        return self._update(ledger, status="built", built=True, compile_us=compile_us)

    def fail(self, ledger, reason, *, compile_us=None, run_us=0, wall_us=None):
        item = self._active(ledger)
        if item.built and compile_us is not None:
            raise ValueError("compile effort already recorded")
        return self._update(
            ledger,
            status="failed",
            reasons=(reason,),
            compile_us=item.compile_us if compile_us is None else compile_us,
            run_us=run_us,
            wall_us=wall_us,
        )
