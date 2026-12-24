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

"""Freeze paid scheduled observations once and audit native records against raw blocks."""

from dataclasses import dataclass
import json
from typing import Optional, Tuple

import tvm
from tvm import meta_schedule as ms
from tvm.meta_schedule.database.records import read_records
from .. import tuning
from ..compiler.history import _reference
from ..model import _Document, VERSION
from ..validation import journal
from . import artifacts, protocol as p


@dataclass(frozen=True)
class Calibration(_Document):
    """One bounded sequence for a backend and measurement boundary."""

    item: p.Item
    binary: str
    blocks: Tuple[p.Block, ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        if self.item != p.anchor(self.item.backend, self.item.boundary):
            raise ValueError("unexpected calibration anchor")
        p._hash(self.binary)
        if len(self.blocks) > len(p.COUNTS):
            raise ValueError("calibration budget exceeded")

    def count(self, clock):
        result = p.choose_count(clock, self.blocks)
        if result is None:
            raise ValueError("unfinished calibration")
        return result


@dataclass(frozen=True)
class Outcome(_Document):
    """An attempt remains paid if it failed before producing a usable observation."""

    item: p.Item
    binary: Optional[artifacts.Binary]
    observation: Optional[p.Observation]
    reason: Optional[str]
    compile_us: float
    run_us: float
    wall_us: float
    timestamp_ns: int
    version: int = VERSION

    def _check(self):
        super()._check()
        if self.timestamp_ns <= 0 or min(self.compile_us, self.run_us, self.wall_us) < 0:
            raise ValueError("invalid attempt effort")
        if self.reason is None and (self.binary is None or self.observation is None):
            raise ValueError("missing successful evidence")
        if self.reason is not None and not self.reason.strip():
            raise ValueError("empty failure reason")
        if not self.binary and self.run_us:
            raise ValueError("cannot execute without a build")

    def samples(self, clock, calibration):
        """Only fully checked, calibrated observations of this binary may enter MS."""
        obs = self.observation
        if self.reason or not calibration or not clock:
            raise ValueError("failed or uncalibrated attempt")
        if (
            obs.item != self.item.key
            or artifacts.origin(self.item).key != self.binary.item
            or obs.binary != self.binary.sha256
            or self.item.group != calibration.item.group
            or obs.number != calibration.count(clock)
            or (self.item == calibration.item and obs.binary != calibration.binary)
        ):
            raise ValueError("observation, binding or calibration mismatch")
        return obs.samples(clock)


def _check(study, entries):
    """Accept an exact prefix. Never create missing submissions to fill a budget."""
    backend = str(study.base.target.kind.name)
    mode = "union" if study.planner.plan.manifest.config.union else "separate"
    if len(entries) > len(study.planner.plan.initial):
        raise ValueError("queue length exceeded")
    for slot, entry in enumerate(entries, 1):
        item = entry.item
        if item != p.Item(backend, "scheduled", mode, slot):
            raise ValueError("changed scheduled queue order")
        binary = entry.binary
        if binary and (
            binary.contract != study.contract.key
            or binary.item != item.key
            or binary.program != study.planner.plan.initial[slot - 1].digest
            or binary.imports != artifacts._imports(study, item)
        ):
            raise ValueError("changed measured program or deployment")


def freeze(folder, study, entries, clock, calibration):
    """Project the durable paid prefix onto the native database before graph sampling."""
    _check(study, entries)
    folder.mkdir()
    planner = study.planner
    workloads, slots = journal._workloads(planner)
    ledger = planner.start()
    data = []
    for entry in entries:
        ledger = planner.submit(ledger)
        if ledger.active.candidate != planner.plan.initial[entry.item.index - 1].id:
            raise ValueError("submission queue drift")
        if not entry.binary:
            ledger = planner.fail(
                ledger, entry.reason, compile_us=entry.compile_us, wall_us=entry.wall_us
            )
            continue
        ledger = planner.built(ledger, compile_us=entry.compile_us)
        effort = dict(run_us=entry.run_us, wall_us=entry.wall_us)
        if entry.reason:
            ledger = planner.fail(ledger, entry.reason, **effort)
            continue
        db = ms.database.MemoryDatabase()
        obs = planner.observe(
            ledger,
            db,
            run_secs=entry.samples(clock, calibration),
            correct=True,
            launch_ok=True,
            timestamp=entry.timestamp_ns / 1e9,
        )
        ledger = planner.complete(ledger, obs, database=db, **effort)
        if ledger.attempts[-1].status != "completed":
            raise ValueError("native scheduled program rejected")
        (record,) = db.get_all_tuning_records()
        data.append(journal._line([slots[obs.trial.context], record.as_json()]))
    journal.publish_new(
        folder / journal.WORKLOADS, b"".join(journal._line(w.as_json()) for w in workloads)
    )
    journal.publish_new(folder / journal.RECORDS, b"".join(data))
    report = planner.report(ledger, database=folder)
    journal.publish_new(folder / "report.json", (report.to_json() + "\n").encode())
    return audit(folder, study, entries, clock, calibration)


def audit(folder, study, entries, clock, calibration):
    """Revalidate all records, including losers, and the complete selected assignment."""
    _check(study, entries)
    planner = study.planner
    report = tuning.Report.from_json((folder / "report.json").read_text())
    if report.plan != planner.plan or len(report.ledger.attempts) != len(entries):
        raise ValueError("report does not match the measured plan")
    workloads, _ = journal._workloads(planner)
    lines = (folder / journal.WORKLOADS).read_text().splitlines()
    if len(lines) != len(workloads) or any(
        not tvm.ir.structural_equal(
            ms.database.Workload.from_json(json.loads(row)).mod, workload.mod
        )
        for row, workload in zip(lines, workloads)
    ):
        raise ValueError("changed native workloads")
    native = iter(read_records(folder))
    for paid, entry in zip(report.ledger.attempts, entries):
        if (
            paid.candidate != planner.plan.initial[entry.item.index - 1].id
            or paid.number != 1
            or paid.built != bool(entry.binary)
            or (paid.compile_us, paid.run_us, paid.wall_us)
            != (entry.compile_us, entry.run_us, entry.wall_us)
            or paid.reasons != ((entry.reason,) if entry.reason else ())
        ):
            raise ValueError("changed paid history")
        if not entry.reason:
            row = next(native, None)
            if (
                not row
                or not paid.observation
                or paid.observation.native != _reference(row)
                or paid.observation.trial.samples != entry.samples(clock, calibration)
                or row.timestamp != entry.timestamp_ns / 1e9
            ):
                raise ValueError("native sample or reference mismatch")
    if next(native, None) is not None:
        raise ValueError("extra native record")
    if planner.report(report.ledger, database=folder) != report or report.selection.errors:
        raise ValueError("changed selection or rejected native record")
    return report
