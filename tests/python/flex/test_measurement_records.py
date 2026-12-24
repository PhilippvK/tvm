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

"""Raw block evidence must reproduce each paid MS record across a cold replay."""

from dataclasses import replace
import pytest

from tvm.flex.dispatch.measurement import artifacts, native, protocol as p, records
from tvm.flex.dispatch.validation import journal

from measurement_fixtures import prepared


def blocks(ns, number=2):
    # Deliberately artificial times in the pytest directory only.
    return tuple(p.Block(number, ns + i, 1, 1, True, True, 0, 0, 0) for i in range(25))


def calibration():
    return records.Calibration(
        p.anchor("c", "scheduled"), "a" * 64, (blocks(900, 1)[0], blocks(1250)[0])
    )


CLOCK = p.Clock(1, 1, 1000)


def outcome(study, slot):
    item = p.Item("c", "scheduled", "separate", slot)
    program = study.planner.plan.initial[slot - 1].digest
    binary = artifacts.Binary(
        item.key,
        study.contract.key,
        program,
        "a" * 64,
        1000,
        90,
        artifacts._imports(study, item),
        {"main": 0},
    )
    obs = p.Observation(item.key, binary.sha256, 2, blocks(8000 - slot * 25), True, True)
    return records.Outcome(item, binary, obs, None, 1000, 4000, 5000, slot)


def test_require_calibrated_paid_program(prepared):
    good = outcome(prepared, 1)
    assert len(good.samples(CLOCK, calibration())) == 20
    for bad in (
        replace(good, observation=replace(good.observation, binary="b" * 64)),
        replace(good, observation=replace(good.observation, number=1, blocks=blocks(7000, 1))),
        replace(good, observation=replace(good.observation, after=False)),
        replace(good, observation=replace(good.observation, item=outcome(prepared, 2).item.key)),
    ):
        with pytest.raises(ValueError):
            bad.samples(CLOCK, calibration())
    with pytest.raises(ValueError, match="anchor"):
        replace(calibration(), item=good.item)


def test_all_twenty_native_and_graph_replay(tmp_path, prepared):
    entries = tuple(outcome(prepared, i) for i in range(1, 21))
    db = tmp_path / "db"
    report = records.freeze(db, prepared, entries, CLOCK, calibration())
    assert report.progress.completed == 20
    assert report.selection.result.estimate.total_us > 0
    assert len(report.selection.result.assignments) == 3
    assert records.audit(db, prepared, entries, CLOCK, calibration()) == report
    with pytest.raises(FileExistsError):
        records.freeze(db, prepared, entries, CLOCK, calibration())
    # Exercise the actual winner graph with this test-only history. No clocks are read.
    item = p.Item("c", "graph", "separate")
    binary = artifacts.build(tmp_path / "graph", prepared, item, report=report, database=db)
    native.compile_bridge(tmp_path / "bridge.so")
    bridge = native.Bridge(tmp_path / "bridge.so")
    artifacts.load(tmp_path / "graph", binary, prepared, item, bridge).check()
    changed = replace(entries[0].observation, blocks=blocks(7999))
    with pytest.raises(ValueError, match="native|sample"):
        records.audit(
            db,
            prepared,
            (replace(entries[0], observation=changed),) + entries[1:],
            CLOCK,
            calibration(),
        )
    path = db / journal.RECORDS
    path.write_bytes(path.read_bytes() * 2)
    with pytest.raises(ValueError, match="native"):
        records.audit(db, prepared, entries, CLOCK, calibration())


def test_failed_build_and_block_are_paid_without_records(tmp_path, prepared):
    row = outcome(prepared, 1)
    failed = replace(row, reason="build_timeout", binary=None, observation=None, run_us=0)
    invalid = replace(outcome(prepared, 2), reason="guard_failure", observation=None)
    db = tmp_path / "partial"
    report = records.freeze(db, prepared, (failed, invalid), CLOCK, calibration())
    assert (report.progress.failed, report.progress.remaining) == (2, 18)
    assert (db / journal.RECORDS).read_bytes() == b""
    with pytest.raises(ValueError, match="queue"):
        records.freeze(tmp_path / "duplicate", prepared, (failed, failed), CLOCK, calibration())
    with pytest.raises(ValueError, match="program"):
        records.freeze(
            tmp_path / "forged",
            prepared,
            (replace(row, binary=replace(row.binary, program="1" * 64)),),
            CLOCK,
            calibration(),
        )
