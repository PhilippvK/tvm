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

"""Exercise accounting, cancellation and all four compiler paths without a native clock."""

import json
import os
import time
import pytest

from tvm.flex.dispatch.measurement import (
    engine as e,
    host,
    native,
    pilot,
    protocol as p,
    records,
    workers,
    workspace as w,
)
from measurement_fixtures import fixture, domain
from test_measurement_host import reading


class Broken:
    def call(self, *args, **kwargs):
        raise TimeoutError("deliberate")


def test_budget_does_not_restart_or_replace_charges(tmp_path):
    root = tmp_path / "test"
    w.initialize(root, domain(), fixture)
    begin = time.monotonic_ns()
    run = e.Run(root, begin)
    first, second = p.order()[:2]
    with pytest.raises(ValueError, match="order"):
        run.charge(second)
    run.charge(first)
    with pytest.raises(FileExistsError):
        e.Run(root, begin).charge(first)
    run.compile(first, Broken())
    result = run.finish(first)
    assert result.reason.startswith("build") and result.binary is None
    assert (root / "charges" / f"{first.key}.json").exists()
    with pytest.raises(ValueError, match="finished"):
        run.finish(first)
    with pytest.raises(TimeoutError):
        e.Run(root, begin - int(1e9 * p.WALL_SECONDS)).charge(first)


def test_failed_gate_cannot_start_the_window(tmp_path, monkeypatch):
    from dataclasses import replace

    if not host.PAIR < os.sched_getaffinity(0):
        pytest.skip("approved CPU set unavailable")
    monkeypatch.setattr(host, "probe", lambda cpus: replace(reading(), sibling_ticks=10))
    with pytest.raises(ValueError, match="idle core"):
        e.launch(tmp_path, tmp_path / "unavailable", fixture)
    assert not (tmp_path / "measured").exists()


def test_no_window_reentry_after_interruption(tmp_path):
    (tmp_path / "measured").mkdir()
    with pytest.raises(FileExistsError, match="already"):
        e.launch(tmp_path, tmp_path / "no-proof", fixture)


class UntimedWorker:
    """Run the real correctness ABI. Only pytest supplies artificial block values."""

    def call(self, fn, *args, seconds):
        assert 0 < seconds <= p.OBSERVATION_SECONDS
        return fn(*args)


def fake_block(call, n):
    call.check(n)
    return p.Block(n, 400 * n, 1, 1, True, True, 0, 0, 0)


@pytest.fixture(scope="module")
def full_fixture(tmp_path_factory):
    if not host.PAIR < os.sched_getaffinity(0):
        pytest.skip("approved CPU set unavailable")
    root = tmp_path_factory.mktemp("exercise") / "pytest"
    contract = p.Contract(
        "pytest",
        {"admission": reading().to_dict(), "policy": host.policy()},
        host.toolchain(),
        pilot.QUEUE,
    )
    w.initialize(root, contract, fixture)
    with pytest.MonkeyPatch.context() as mp, host.reserve(root):
        mp.setattr(host, "assert_worker", lambda: None)
        mp.setattr(native, "sibling_ticks", lambda: 0)
        mp.setattr(native.Bridge, "resolution", lambda self: p.Clock(1, 1, 1000))
        mp.setattr(native.Invocation, "measure", fake_block)
        run = e.Run(root, time.monotonic_ns())
        run.setup(contract)
        with workers.Process() as builder:
            run.build_queue(builder)
        worker = UntimedWorker()
        w.save(root / "worker.json", {"pid": os.getpid()})
        workers.clock(root)
        run.sample_queue(worker)
        run.freeze()
        run.graphs(worker)
        w.save(root / "end.json", run.summary())
        assert not run.stopped
        assert run.charged == list(p.order())
        assert len(run.completed) == 106
        assert len(run.builds) == 94
        for item in p.order():
            row = records.Outcome.from_json((root / "outcomes" / f"{item.key}.json").read_text())
            assert not row.reason, (item.key, row.reason)
        assert len(set(run.winners.values())) == 4
        assert (
            len(
                {
                    run.builds[item.key]["pid"]
                    for item in p.order()
                    if item.boundary == "graph" and item.label in p.PARTITIONS
                }
            )
            == 4
        )
        assert len(list((root / "calibration").glob("*.json"))) == 6
    return root


def test_freeze_and_four_clean_replays(full_fixture):
    data = json.loads((full_fixture / "frozen.json").read_text())
    assert len(set(data.values())) == 4 and all(data.values())
    assert len(list((full_fixture / "raw").glob("*.jsonl"))) == 112


def test_audit_and_paired_summary(full_fixture):
    from tvm.flex.dispatch.measurement import report

    root = full_fixture
    with pytest.raises(ValueError, match="measured"):
        report.read(root)
    info = report.inventory(root)
    assert info["candidate_attempts"] == 80 and info["debited_calls"] == 106 * 102 + 6 * 7
    summary = report._audit(root, w.read_contract(root), info)
    assert len(summary["binaries"]) == 94
    assert len(summary["conditions"]) == 4
    for condition in summary["conditions"].values():
        assert condition["comparison"]["serial_us"] == pytest.approx(1.2)
        assert condition["comparison"]["graph_minus_serial_us"] == pytest.approx(-0.8)
        assert len(condition["assignments"]) == 3
    assert all(
        v["union_minus_separate_us"] == 0 for rows in summary["paired"].values() for v in rows
    )


def test_local_timer_shortfall_blocks_one_group_and_contention_stops_window(tmp_path):
    class Reject:
        def __init__(self, reason):
            self.reason = reason

        def call(self, *args, **kwargs):
            raise ValueError(self.reason)

    run = e.Run(tmp_path, time.monotonic_ns())
    item = p.order()[0]
    _, reason = run._invoke(Reject("insufficient timer resolution"), item, False)
    assert reason == run.blocked[item.group] and not run.stopped
    _, reason = run._invoke(Reject("competing work on reserved sibling"), p.order()[1], True)
    assert run.stopped == reason


def test_pending_charges_left_in_terminal_log(tmp_path):
    root = tmp_path / "cancel"
    w.initialize(root, domain(), fixture)
    run = e.Run(root, time.monotonic_ns())
    for item in p.order()[:3]:
        run.charge(item)
    run.cancel("changed placement")
    assert run.summary()["failed"] == 3
    assert run.summary()["unused"] == 103
    assert len(list((root / "outcomes").glob("*.json"))) == 3


def test_worker_failure_precedes_charges_and_builds(tmp_path, monkeypatch):
    root = tmp_path / "check"
    w.initialize(root, domain(), fixture)
    run = e.Run(root, time.monotonic_ns())

    def fail(_worker, fn, *_args, seconds):
        assert fn is workers.start
        raise ValueError("affinity changed")

    monkeypatch.setattr(workers.Process, "call", fail)
    monkeypatch.setattr(run, "build_queue", lambda _: pytest.fail("charged before worker check"))
    with pytest.raises(ValueError, match="affinity"):
        run.execute(set(range(36)))
    assert not run.charged
    assert not list((root / "charges").iterdir())
    assert not (root / "clock-debit.json").exists()
