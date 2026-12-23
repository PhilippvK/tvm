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

"""Operate one serial FLEX study. Every submission has a durable budget owner."""

from dataclasses import replace
from pathlib import Path

from .. import tuning
from . import adapter, journal
from .protocol import Simulation


class Session:
    """Exclusive progress on one caller-owned directory of synthetic evidence."""

    def __init__(self, study, folder, state):
        self.study = study
        self.folder = folder
        self._state = state

    @classmethod
    def create(cls, study, folder):
        """Create a fresh study directory, never adopting existing native records."""
        folder = Path(folder).resolve()
        if folder.exists():
            raise ValueError("study directory already exists")
        study.validate()
        folder.mkdir(parents=True)
        with journal.locked(folder):
            state = journal.initialize(folder, study)
        return cls(study, folder, state)

    @classmethod
    def resume(cls, study, folder, *, simulations=None):
        """Restore or reconcile one interrupted submission without resubmitting it."""
        folder = Path(folder).resolve()
        with journal.locked(folder):
            saved = journal.load(folder)
            cls._check_requests(saved, simulations)
            state = journal.recover(folder, study, saved)
        return cls(study, folder, state)

    @staticmethod
    def _check_requests(state, simulations):
        if simulations is not None and (
            state.simulations != tuple(simulations[: len(state.simulations)])
            or any(item.number != 1 for item in state.ledger.attempts)
        ):
            raise ValueError("recipe differs from the paid simulation sequence")

    @classmethod
    def open_completed(cls, study, folder, *, simulations=None):
        """Open terminal evidence for verification without performing any recovery."""
        folder = Path(folder).resolve()
        with journal.locked(folder):
            session = cls(study, folder, journal.load(folder))
            cls._check_requests(session._checked(), simulations)
            if len(session.ledger.attempts) != session.planner.plan.budget:
                raise ValueError("incomplete validation session")
        return session

    @property
    def planner(self):
        return self.study.planner

    @property
    def ledger(self):
        return self._state.ledger

    @property
    def outcomes(self):
        return self._state.outcomes

    def _checked(self):
        state = journal.load(self.folder)
        if state != self._state or state.pending or state.ledger.active:
            raise ValueError("stale or interrupted session, resume before proceeding")
        journal.validate(self.folder, self.study, state)
        return state

    def report(self):
        """Recheck history and build a standard portable Stage 8D report."""
        with journal.locked(self.folder):
            state = self._checked()
            return self.planner.report(state.ledger, database=self.folder)

    def step(self, simulation, *, repeat=None):
        """Charge one submission, with an explicit optional retry of a prior attempt."""
        if (
            not isinstance(simulation, Simulation)
            or len(simulation.samples) != self.study.contract.protocol.repeats
        ):
            raise ValueError("expected simulated samples matching the protocol")
        with journal.locked(self.folder):
            state = self._checked()
            ledger = self.planner.submit(state.ledger, repeat=repeat)
            self._state = journal.save(
                self.folder,
                replace(state, ledger=ledger, simulations=state.simulations + (simulation,)),
            )

            def built():
                ledger = self.planner.built(self.ledger, compile_us=simulation.compile_us)
                self._state = journal.save(self.folder, replace(self._state, ledger=ledger))

            try:
                result = adapter.execute(self.folder, self.study, ledger.active, simulation, built)
            except KeyboardInterrupt:
                result = journal.Outcome(ledger.active.id, "cancelled", cancelled=True)
            except Exception as err:
                reason = "runner_failed" if self.ledger.active.built else "build_failed"
                result = journal.Outcome(ledger.active.id, reason, detail=str(err)[-1024:])
            if result.reason:
                ledger = self.planner.fail(
                    self.ledger,
                    result.reason,
                    compile_us=None if self.ledger.active.built else simulation.compile_us,
                    run_us=simulation.run_us if self.ledger.active.built else 0,
                    wall_us=simulation.wall_us,
                )
                final = replace(self._state, ledger=ledger, outcomes=state.outcomes + (result,))
                self._state = journal.save(self.folder, final)
            else:
                self._state = journal.save(self.folder, replace(self._state, pending=result))
                self._state = journal.finish(self.folder, self.study, self._state)
            return self.ledger.attempts[-1]

    def verify(self, *, expected=None, mlf=None):
        """Compare complete inference with the frozen reference and standalone imports."""
        from .verify import verify

        with journal.locked(self.folder):
            self._checked()
            return verify(self.study, self.folder, self._state, expected=expected, mlf=mlf)
