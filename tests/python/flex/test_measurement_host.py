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

"""Run admission and work isolation for the measured serial adapter."""

from dataclasses import replace
import os

import pytest

from tvm.flex.dispatch.measurement import host, protocol as p


def reading():
    return host.Admission(
        tuple(range(36)),
        (1, 19),
        "Intel(R) Core(TM) i9-10980XE CPU @ 3.00GHz",
        "9.4.0",
        "18.1.8",
        "powersave",
        "0",
        12345678,
        100,
        0,
        0,
    )


def test_idle_core_gate_is_fail_closed():
    reading().require()
    for changed in (
        dict(cpus=(1, 2)),
        dict(siblings=(1, 20)),
        dict(model="other"),
        dict(governor=""),
        dict(no_turbo="unknown"),
        dict(available_kib=0),
        dict(gcc="9.3.0"),
        dict(llvm="18.0"),
        dict(target_ticks=1),
        dict(sibling_ticks=1),
        dict(sample_ticks=0),
    ):
        with pytest.raises(ValueError):
            replace(reading(), **changed).require()


def test_reservation_and_affinity_cleanup(tmp_path):
    cpus = os.sched_getaffinity(0)
    if {p.CPU, p.SIBLING} < cpus:
        with pytest.raises(RuntimeError, match="deliberate"):
            with host.reserve(tmp_path):
                assert p.CPU not in os.sched_getaffinity(0)
                assert p.SIBLING not in os.sched_getaffinity(0)
                with pytest.raises(ValueError, match="reserved"):
                    with host.reserve(tmp_path):
                        pass
                raise RuntimeError("deliberate")
        assert os.sched_getaffinity(0) == cpus


def test_new_run_binding_is_not_a_synthetic_identity(monkeypatch):
    for key in host.THREADS:
        monkeypatch.setenv(key, "1")
    tools = host.toolchain()
    domain = p.Contract("probe", reading().to_dict(), tools, "f" * 64)
    assert p.Contract.from_json(domain.to_json()) == domain
    assert len(tools["libtvm"]) == len(tools["native_source"]) == 64
    assert tools["gcc_flags"] == ("-O3",)
    assert tools["threads"]["TVM_NUM_THREADS"] == "1"
    assert tools["threads"]["OPENBLAS_NUM_THREADS"] == "1"
    monkeypatch.setenv("TVM_NUM_THREADS", "2")
    with pytest.raises(ValueError, match="worker"):
        host.assert_worker()


def test_first_thread_count_query_cannot_silently_change_affinity(monkeypatch):
    for name in host.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TVM_BIND_THREADS", "0")
    mask = {p.CPU}
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(mask))

    def initialize():
        mask.clear()
        mask.add(8)
        return 1

    monkeypatch.setattr(host.tvm.runtime, "num_threads", initialize)
    with pytest.raises(ValueError, match="affinity"):
        host.assert_worker()


@pytest.mark.parametrize("binding", [None, "1"])
def test_worker_must_own_its_pin(monkeypatch, binding):
    for name in host.THREADS:
        monkeypatch.setenv(name, "1")
    if binding is None:
        monkeypatch.delenv("TVM_BIND_THREADS", raising=False)
    else:
        monkeypatch.setenv("TVM_BIND_THREADS", binding)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {p.CPU})
    monkeypatch.setattr(host.tvm.runtime, "num_threads", lambda: 1)
    with pytest.raises(ValueError, match="TVM_BIND_THREADS"):
        host.assert_worker()


def test_explicit_worker_placement_is_fingerprinted(monkeypatch):
    monkeypatch.setenv("TVM_BIND_THREADS", "0")
    assert host.toolchain()["tvm_bind_threads"] == "0"
