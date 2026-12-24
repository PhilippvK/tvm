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

"""Run the calibration supervisor against an isolated, synthetic worker and compiler."""

from contextlib import nullcontext
from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

from tvm.flex.dispatch.measurement import (
    artifacts,
    host,
    native,
    protocol as p,
    workers,
    workspace as w,
)
from tvm.flex.dispatch.measurement.calibration import engine, deployment as dep, rules
from test_measurement_host import reading


def fixture(path):
    path.mkdir()
    for name in ("graph.relay", "profile.json"):
        (path / name).write_text("test-only")


@pytest.fixture
def lab(monkeypatch, tmp_path):
    """No clock read, affinity change, kernel call or native build in this fixture."""
    state = SimpleNamespace(
        times=[5000] * 1000,
        builds=[],
        checks=[],
        measures=[],
        probes=[],
        tick=0,
        policy={"governor": "testing"},
        tools={
            "compiler_revision": "simulated",
            "threads": {k: "1" for k in host.THREADS},
            "tvm_bind_threads": "0",
        },
        stop=None,
    )

    class Process:
        def __init__(self, *, pinned=False):
            self.pinned = pinned

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def call(self, fn, *args, seconds):
            assert 0 < seconds <= 60
            if fn.__name__ == "execute":
                assert seconds <= 30 and self.pinned
            if state.stop == fn.__name__:
                raise TimeoutError("simulated timeout")
            state.pinned = self.pinned
            return fn(*args)

    def prepare(root, domain, backend, mode, *, publish=False, packing=None):
        assert mode == "separate"
        path = root / "plans" / f"{backend}-{mode}.json"
        data = dict(protocol=domain.condition(backend, mode))
        (w.save if publish else w.match)(path, data)
        return SimpleNamespace(contract=SimpleNamespace(key=data["protocol"]))

    def build(path, study, item):
        path.mkdir()
        state.builds.append(item.key)
        binary = path / "model.so"
        binary.write_text(item.key)
        if item.boundary == "graph":
            (path / "graph.json").write_text("test")
        return artifacts.Binary(
            item.key,
            study.contract.key,
            "3" * 64,
            artifacts.digest(binary),
            binary.stat().st_size,
            1,
            (),
            {},
        )

    def load(path, program, study, item, bridge, *, costs=None):
        assert bridge.counts == rules.COUNTS
        assert artifacts.digest(path / "model.so") == program.sha256
        if costs is not None:
            costs.update(stage_ns=5, load_ns=10)

        def measure(n):
            state.measures.append(n)
            value = state.times.pop(0)
            return p.Block(n, value, 1, 1, True, True, 0, state.tick, 0)

        return SimpleNamespace(
            measure=measure,
            check=lambda: state.checks.append(item.key),
            batch=SimpleNamespace(verify=lambda n: None),
            reset_ns=7,
        )

    monkeypatch.setattr(workers, "Process", Process)
    monkeypatch.setattr(host, "reserve", lambda root: nullcontext(set(range(36))))
    monkeypatch.setattr(
        host, "probe", lambda allowed: state.probes.pop(0) if state.probes else reading()
    )
    monkeypatch.setattr(host, "toolchain", lambda: state.tools)
    monkeypatch.setattr(host, "policy", lambda: state.policy)
    monkeypatch.setattr(host, "assert_worker", lambda: None)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {p.CPU} if state.pinned else {0})
    monkeypatch.setattr(native, "compile_bridge", lambda path: path.write_bytes(b"untimed"))
    monkeypatch.setattr(
        native,
        "Bridge",
        lambda path, counts: SimpleNamespace(
            counts=counts, resolution=lambda: p.Clock(1, 2, p.CLOCK_READS)
        ),
    )
    monkeypatch.setattr(native, "sibling_ticks", lambda: 0)
    monkeypatch.setattr(w, "prepare", prepare)
    monkeypatch.setattr(artifacts, "build", build)
    monkeypatch.setattr(artifacts, "load", load)
    monkeypatch.setattr(artifacts, "validate", lambda *args: None)
    state.base = tmp_path
    state.pre = tmp_path / "preflight"
    state.root = tmp_path / "measured"
    state.preflight = engine.preflight(tmp_path, fixture)
    return state


def test_six_preflight_checks_only(lab):
    keys = [i.key for i in rules.ANCHORS]
    assert lab.builds == lab.checks == keys and not lab.measures
    assert not (lab.pre / "clock.json").exists()
    assert dep.verify(lab.pre, lab.tools) == lab.preflight
    with pytest.raises(FileExistsError):
        engine.preflight(lab.base, fixture)
    assert lab.builds == keys


def test_one_window_and_no_native_records(lab):
    engine.launch(lab.base, fixture)
    assert len(lab.measures) == 6 * 28 and len(lab.checks) == 6 + 2 * 6
    assert len(lab.builds) == 12
    assert dep.read(lab.root).key != dep.read(lab.pre).key
    assert not list(lab.root.rglob("*tuning_record*"))
    with pytest.raises(FileExistsError):
        engine.launch(lab.base, fixture)
    assert len(lab.builds) == 12


@pytest.mark.parametrize(
    "file",
    [
        "bridge.so",
        "inputs/profile.json",
        "plans/c-separate.json",
        "builds/llvm-tile-unrolled-00/model.so",
        "builds/c-graph-trivial-00/graph.json",
        "worker.json",
    ],
)
def test_changed_preflight_prevents_entry(lab, file):
    (lab.pre / file).write_text("replaced")
    with pytest.raises(ValueError):
        engine.launch(lab.base, fixture)
    assert not lab.root.exists()


def test_toolchain_and_host_before_entry(lab):
    lab.tools["compiler_revision"] = "drift"
    with pytest.raises(ValueError):
        engine.launch(lab.base, fixture)
    lab.tools["compiler_revision"] = "simulated"
    lab.probes = [replace(reading(), target_ticks=1)]
    with pytest.raises(ValueError, match="idle core"):
        engine.launch(lab.base, fixture)
    assert not lab.root.exists()


@pytest.mark.parametrize("stop", ["build", "execute"])
def test_interrupted_or_timed_out_window_is_spent(lab, stop):
    lab.stop = stop
    with pytest.raises(TimeoutError):
        engine.launch(lab.base, fixture)
    assert (lab.root / "end.json").exists()
    with pytest.raises(FileExistsError):
        engine.launch(lab.base, fixture)
    assert not lab.measures


def test_busy_second_gate_blocks_clock_and_all_debits(lab):
    lab.probes = [reading(), replace(reading(), sibling_ticks=2)]
    with pytest.raises(ValueError, match="idle core"):
        engine.launch(lab.base, fixture)
    assert lab.root.exists() and not (lab.root / "clock-debit.json").exists()
    assert not lab.measures


def test_native_placement_failure_stops_all_comparisons(lab):
    lab.tick = 1
    with pytest.raises(ValueError, match="competing"):
        engine.launch(lab.base, fixture)
    assert lab.measures == [1]
    assert (lab.root / "end.json").exists()


def test_wall_limit():
    with pytest.raises(TimeoutError):
        engine.remaining(1, p.OBSERVATION_SECONDS, now=(rules.WALL_SECONDS + 1) * 10 ** 9)
    assert engine.remaining(0, 60, now=899 * 10 ** 9) == 1


def test_simulated_compiler_drift_stops_before_clock(lab, monkeypatch):
    original = artifacts.build

    def changed(path, study, item):
        value = original(path, study, item)
        return replace(value, text_bytes=2)

    monkeypatch.setattr(artifacts, "build", changed)
    with pytest.raises(ValueError, match="differs from preflight"):
        engine.launch(lab.base, fixture)
    assert (lab.root / "end.json").is_file() and not (lab.root / "clock-debit.json").exists()


def test_interruption_abandons_window(lab, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(engine, "_run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        engine.launch(lab.base, fixture)
    with pytest.raises(FileExistsError):
        engine.launch(lab.base, fixture)


def test_no_window_after_preflight_directory_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        engine.launch(tmp_path, fixture)
    assert not (tmp_path / "measured").exists()
