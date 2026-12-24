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

"""Child-process isolation, cold compilation and single-use clock gate."""

import os
import time

import pytest

from tvm.flex.dispatch.measurement import (
    artifacts,
    host,
    native,
    pilot,
    protocol as p,
    workers,
    workspace as w,
)
from measurement_fixtures import fixture


def test_timeout_stops_worker_without_restart():
    with workers.Process() as proc:
        pid = proc.call(os.getpid, seconds=15)
        assert pid != os.getpid()
        with pytest.raises(TimeoutError):
            proc.call(time.sleep, 2, seconds=0.1)
        with pytest.raises(RuntimeError, match="stopped"):
            proc.call(os.getpid, seconds=10)


def test_wrong_affinity_and_preflight_refuse_timer(tmp_path):
    root = tmp_path / "proof"
    domain = p.Contract(w.CHECK, {"host": "test"}, host.toolchain(), pilot.QUEUE)
    w.initialize(root, domain, fixture)
    with pytest.raises(ValueError):
        workers.clock(root)
    assert not (root / "clock.json").exists()


def test_clean_compiler_and_excluded_setup_costs(tmp_path):
    root = tmp_path / "clean"
    domain = p.Contract("pytest", {"host": "test"}, host.toolchain(), pilot.QUEUE)
    w.initialize(root, domain, fixture)
    native.compile_bridge(root / "bridge.so")
    bridge = native.Bridge(root / "bridge.so")
    packing = {}
    study = w.prepare(root, domain, "c", "separate", publish=True, packing=packing)
    assert packing and min(packing.values()) >= 0
    if not host.PAIR < os.sched_getaffinity(0):
        pytest.skip("approved CPU set unavailable")
    with host.reserve(tmp_path), workers.Process() as proc:
        for item in (p.Item("c", "scheduled", "separate", 19), p.Item("c", "graph", "default")):
            pid = proc.call(workers.build, root, item, seconds=60)
            assert pid != os.getpid()
            program = w.binary(root, item)
            cost = {}
            invocation = artifacts.load(
                w.path(root, item), program, study, item, bridge, costs=cost
            )
            invocation.check()
            assert cost["load_ns"] > 0 and cost["stage_ns"] > 0
            assert not (root / "clock.json").exists()


def test_fresh_pool_retains_the_inherited_worker_mask(tmp_path, monkeypatch):
    # Exercise TVM's first thread pool initialization in a real, separate interpreter.
    if not host.PAIR < os.sched_getaffinity(0):
        pytest.skip("approved CPU set unavailable")
    for name in host.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TVM_BIND_THREADS", "0")
    with host.reserve(tmp_path), workers.Process(pinned=True) as worker:
        for _ in range(2):
            worker.call(host.assert_worker, seconds=15)
            assert worker.call(os.sched_getaffinity, 0, seconds=5) == {p.CPU}


def test_untimed_start_never_enters_a_clock_domain(tmp_path, monkeypatch):
    root = tmp_path / "check"
    monkeypatch.setenv("TVM_BIND_THREADS", "0")
    w.initialize(
        root, p.Contract(w.CHECK, {"host": "test"}, host.toolchain(), pilot.QUEUE), fixture
    )
    monkeypatch.setattr(host, "assert_worker", lambda: None)
    with pytest.raises(ValueError, match="unapproved|untimed"):
        workers.clock(root)
    assert not (root / "clock-debit.json").exists()


def test_untimed_start_primes_every_plan_and_keeps_clock_closed(tmp_path, monkeypatch):
    root = tmp_path / "proof"
    monkeypatch.setenv("TVM_BIND_THREADS", "0")
    domain = p.Contract(w.CHECK, {"host": "test"}, host.toolchain(), pilot.QUEUE)
    w.initialize(root, domain, fixture)
    calls = []
    monkeypatch.setattr(host, "assert_worker", lambda: None)
    monkeypatch.setattr(w, "verify_check", lambda directory, tools: calls.append("verified"))
    monkeypatch.setattr(
        w, "prepare", lambda directory, d, backend, mode: calls.append((backend, mode))
    )
    monkeypatch.setattr(workers, "_bridge", lambda directory: calls.append("loaded"))
    assert workers.start(root, True) == os.getpid()
    assert calls == ["verified", *w.CONDITIONS, "loaded"]
    with pytest.raises(ValueError, match="unapproved|untimed"):
        workers.clock(root)
    assert not (root / "clock-debit.json").exists()
    assert not list((root / "charges").iterdir())


def test_worker_preflight_rejects_a_measured_domain(tmp_path, monkeypatch):
    root = tmp_path / "measured"
    w.initialize(
        root, p.Contract("host-serial-1", {"host": "test"}, host.toolchain(), pilot.QUEUE), fixture
    )
    monkeypatch.setattr(host, "assert_worker", lambda: None)
    with pytest.raises(ValueError, match="unapproved|untimed"):
        workers.start(root, True)
    assert not (root / "worker.json").exists()
