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

"""One serial writer, a frozen workload table and recoverable native row publication."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
import os
from tempfile import NamedTemporaryFile
from typing import Optional, Tuple

import tvm
from tvm import meta_schedule as ms
from tvm.meta_schedule.database.records import read_records
from .. import tuning
from ..compiler.history import _reference
from ..model import _Document, VERSION
from .protocol import Check, Contract, Import, Simulation


WORKLOADS = "database_workload.json"
RECORDS = "database_tuning_record.json"


@dataclass(frozen=True)
class Outcome(_Document):
    """Sidecar for one terminal attempt, including failures without native records."""

    attempt: str
    reason: Optional[str] = None
    detail: str = ""
    polls: int = 0
    cancelled: bool = False
    check: Optional[Check] = None
    imports: Tuple[Import, ...] = ()
    version: int = VERSION

    def _check(self):
        super()._check()
        if self.polls < 0 or (
            self.reason is None and (not self.check or not self.check.ok or self.cancelled)
        ):
            raise ValueError("success requires completed correctness evidence")


@dataclass(frozen=True)
class Checkpoint(_Document):
    ledger: tuning.Ledger
    outcomes: Tuple[Outcome, ...] = ()
    simulations: Tuple[Simulation, ...] = ()
    pending: Optional[Outcome] = None
    version: int = VERSION

    def _check(self):
        super()._check()
        active = self.ledger.active
        for item, request in zip(self.ledger.attempts, self.simulations, strict=True):
            if item.built and item.compile_us != request.compile_us:
                raise ValueError("submitted build effort changed")
            if item.observation:
                if (
                    request.fault
                    or item.observation.trial.samples != request.samples
                    or item.observation.trial.unit != "s"
                    or item.run_us != request.run_us
                    or item.wall_us != request.wall_us
                ):
                    raise ValueError("native result differs from the submitted simulation")
        for item, proof in zip(
            self.ledger.attempts[:-1] if active else self.ledger.attempts,
            self.outcomes,
            strict=True,
        ):
            if item.id != proof.attempt or item.reasons != (
                (proof.reason,) if proof.reason else ()
            ):
                raise ValueError("outcome does not belong to this attempt")
        if self.pending:
            p = self.pending
            if (
                not active
                or not active.built
                or p.attempt != active.id
                or p.reason
                or self.simulations[-1].fault
            ):
                raise ValueError("pending result does not match the active build")


@contextmanager
def locked(folder):
    """Only one local host driver may recover, submit or publish in this directory."""
    import fcntl

    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise ValueError("validation study already has a writer") from err
        yield
    finally:
        os.close(fd)


def _atomic(path, data, commit):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            commit(stream.name, path)
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            if os.path.exists(stream.name):
                os.unlink(stream.name)


def atomic(path, data):
    _atomic(path, data, os.replace)


def publish_new(path, data):
    """Expose a complete artifact without replacing an existing file or symlink."""
    _atomic(path, data, os.link)


def save(folder, state):
    atomic(folder / "checkpoint.json", (state.to_json() + "\n").encode())
    return state


def load(folder):
    return Checkpoint.from_json((folder / "checkpoint.json").read_text())


def _line(value):
    return (
        json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _workloads(planner):
    pool = ms.database.MemoryDatabase()
    slots = {}
    ids = {}
    for group in planner.spaces.contexts:
        workload = pool.commit_workload(group.context.mod)
        ids[group.id] = slots.setdefault(workload, len(slots))
    return list(slots), ids


def initialize(folder, study):
    planner = study.planner
    workloads, _ = _workloads(planner)
    atomic(folder / "contract.json", (study.contract.to_json() + "\n").encode())
    atomic(folder / "plan.json", (planner.plan.to_json() + "\n").encode())
    atomic(folder / WORKLOADS, b"".join(_line(w.as_json()) for w in workloads))
    atomic(folder / RECORDS, b"")
    return save(folder, Checkpoint(planner.start()))


def validate(folder, study, state):
    """Check all rows, even unused ones, before allowing a write or replay."""
    planner = study.planner
    study.validate()
    if Contract.from_json((folder / "contract.json").read_text()) != study.contract:
        raise ValueError("incompatible validation contract")
    if tuning.Plan.from_json((folder / "plan.json").read_text()) != planner.plan:
        raise ValueError("incompatible validation plan")
    planner.validate(state.ledger)
    protocol = study.contract.protocol
    if any(len(s.samples) != protocol.repeats for s in state.simulations):
        raise ValueError("submitted sample count disagrees with protocol")
    catalog = {k.id: k for k in study.contract.kernels}
    tasks = {t.id: t for t in planner.extraction.study.tasks}
    proofs = state.outcomes + ((state.pending,) if state.pending else ())
    for paid, proof in zip(state.ledger.attempts, proofs):
        if proof.polls > protocol.max_polls or (not proof.reason and not proof.polls):
            raise ValueError("invalid runner poll count")
        if not proof.reason:
            task = tasks[planner.candidates[paid.candidate].task]
            expected_imports = (catalog[task.kernel.id],) if task.kernel else ()
            if proof.imports != expected_imports:
                raise ValueError("standalone imports differ from the paid candidate")
    workloads, _ = _workloads(planner)
    lines = (folder / WORKLOADS).read_text().splitlines()
    if len(lines) != len(workloads):
        raise ValueError("native workload count changed")
    for line, expected in zip(lines, workloads):
        saved = ms.database.Workload.from_json(json.loads(line))
        if not tvm.ir.structural_equal(expected.mod, saved.mod):
            raise ValueError("native workload changed")
    observed = [_reference(r) for r in read_records(folder)]
    expected = [a.observation.native for a in state.ledger.attempts if a.observation]
    if observed[: len(expected)] != expected or len(observed) > len(expected) + int(
        state.pending is not None
    ):
        raise ValueError("native records inconsistent with paid history")
    planner.report(state.ledger, database=folder)
    return observed[len(expected) :]


def publish(folder, row):
    """Publish one additional line atomically. The workload table is never rewritten."""
    path = folder / RECORDS
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError("native record file lost its final newline")
    atomic(path, data + _line(row))


def finish(folder, study, state):
    """Reconcile the only two legal native histories before replacing the ledger."""
    tail = validate(folder, study, state)
    planner = study.planner
    pending = state.pending
    evidence = state.simulations[-1]
    db = ms.database.MemoryDatabase()
    # Synthetic timestamps are one-based submission ordinals, never wall-clock times.
    obs = planner.observe(
        state.ledger,
        db,
        run_secs=evidence.samples,
        correct=True,
        launch_ok=True,
        timestamp=float(len(state.ledger.attempts)),
    )
    ledger = planner.complete(
        state.ledger, obs, database=db, run_us=evidence.run_us, wall_us=evidence.wall_us
    )
    if ledger.attempts[-1].status != "completed":
        raise ValueError("pending evidence failed native schedule verification")
    if tail:
        if tail != [obs.native]:
            raise ValueError("interrupted native write belongs to another result")
    else:
        _, slots = _workloads(planner)
        (record,) = db.get_all_tuning_records()
        publish(folder, [slots[obs.trial.context], record.as_json()])
    final = replace(state, ledger=ledger, outcomes=state.outcomes + (pending,), pending=None)
    validate(folder, study, final)
    return save(folder, final)


def recover(folder, study, state):
    """An interrupted operation with no verified result consumes its existing slot."""
    if state.pending:
        return finish(folder, study, state)
    validate(folder, study, state)
    active = state.ledger.active
    if active:
        reason = "interrupted_build" if not active.built else "interrupted_run"
        ledger = study.planner.fail(state.ledger, reason)
        return save(
            folder,
            replace(state, ledger=ledger, outcomes=state.outcomes + (Outcome(active.id, reason),)),
        )
    return state
