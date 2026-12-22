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

"""Execution budgets, mock pinning and compiler workers without board access."""

from dataclasses import replace
import subprocess
import sys

import pytest
import tvm
import tvm.testing
from tvm.flex.target import Runtime, load_profile, plan_execution, resolve
from tvm.target import Target

K1 = "llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=ime1,rvv -num-cores=8"
# Artificial nonconsecutive CPU IDs. No board numbering is assumed.
ALL = (11, 5, 6, 8, 2, 1, 3, 10)
IME = (5, 8, 1, 10)
TOPOLOGY = {"all": ALL, "ime": IME}


def test_conditional_group_capacity():
    state = resolve(K1)
    assert not state.enabled
    with pytest.raises(ValueError, match="topology"):
        plan_execution(state, family="ime1", pinning_supported=True)
    with pytest.raises(ValueError, match="pinning"):
        plan_execution(state, family="rvv", topology=TOPOLOGY)
    with pytest.raises(ValueError, match="requested"):
        plan_execution(state, family="ime2")
    with pytest.raises(ValueError, match="threads"):
        plan_execution(state, family="ime1", threads=5, topology=TOPOLOGY, pinning_supported=True)
    for name, ids in (("ime1", IME), ("rvv", ALL)):
        plan = plan_execution(state, family=name, topology=TOPOLOGY, pinning_supported=True)
        assert plan.cpu_ids == ids and plan.threads == len(ids)
        assert plan.family == name and plan.runtime.mode == "cpp"
        assert plan.resolution_digest == state.digest
        pinned = []
        for i in range(plan.threads):
            plan.bind_worker(i, lambda worker, cpu: pinned.append((worker, cpu)))
        assert pinned == list(enumerate(ids))
        with pytest.raises(ValueError, match="worker"):
            plan.bind_worker(-1, lambda *_: None)
        with pytest.raises(ValueError, match="worker"):
            plan.bind_worker(len(ids), lambda *_: None)
        with pytest.raises(ValueError, match="pinning"):
            plan.bind_worker(0)
        with pytest.raises(RuntimeError, match="affinity"):
            plan.bind_worker(0, lambda *_: False)


@pytest.mark.parametrize(
    "topology",
    [
        {"ime": IME},
        {"all": ALL},
        {"all": ALL, "ime": (0, 1, 2, 3)},
        {"all": ALL, "ime": (1, 1, 3, 10)},
        {"all": ALL, "ime": (1, 2, 3)},
        {"all": ALL, "ime": (True, 2, 3, 10)},
        {**TOPOLOGY, "other": (2,)},
    ],
)
def test_bad_topology(topology):
    with pytest.raises(ValueError):
        plan_execution(resolve(K1), family="ime1", topology=topology, pinning_supported=True)


def with_profile(tmp_path, profile, options):
    path = tmp_path / "profile.json"
    path.write_text(profile.to_json())
    return resolve(f"c -device=flex_cpu -profile={path} {options}")


def test_declared_topology_and_budget(tmp_path):
    p = load_profile("banana_pi_f3")
    (group,) = p.core.groups
    core = replace(p.core, cpu_ids=ALL, groups=(replace(group, cpu_ids=IME),))
    p = replace(p, core=core)
    state = with_profile(tmp_path, p, "-intrinsics=ime1 -num-cores=2")
    plan = plan_execution(state, family="ime1", pinning_supported=True)
    assert plan.cpu_ids == IME[:2]
    with pytest.raises(ValueError, match="conflict"):
        plan_execution(state, family="ime1", topology={"ime": ALL[:4]}, pinning_supported=True)
    with pytest.raises(ValueError, match="threads"):
        plan_execution(state, family="ime1", threads=3, pinning_supported=True)
    no_affinity = replace(p, runtimes=(Runtime("cpp", "thread_pool"),))
    state = with_profile(tmp_path, no_affinity, "-intrinsics=ime1")
    with pytest.raises(ValueError, match="affinity"):
        plan_execution(state, family="ime1", pinning_supported=True)


def test_cpu_and_crt_runtime_plans(tmp_path):
    host = resolve("llvm -device=flex_cpu -profile=host_scalar -num-cores=3")
    plan = plan_execution(host)
    assert plan.threads == 3 and plan.cpu_ids is None and plan.runtime.threading == "thread_pool"
    assert plan.bind_worker(1) is None
    for invalid in (False, 0, 4):
        with pytest.raises(ValueError, match="threads"):
            plan_execution(host, threads=invalid)
    single = resolve("c -device=flex_cpu -profile=portable_crt")
    assert plan_execution(single).threads == 1
    assert plan_execution(single).runtime.threading == "none"
    p = single.profile
    threaded = replace(p, core=replace(p.core, count=2), runtimes=(Runtime("crt", "external"),))
    crt = with_profile(tmp_path, threaded, "-num-cores=2")
    assert plan_execution(crt).threads == 2 and plan_execution(crt).runtime.mode == "crt"
    assert plan_execution(crt, threads=1).threads == 1


@tvm.testing.requires_llvm
def test_worker_uses_embedded_profile_for_lowering(tmp_path):
    path = tmp_path / "profile.json"
    profile = replace(load_profile("host_scalar"), name="worker_cpu")
    path.write_text(profile.to_json())
    target = Target(f"llvm -device=flex_cpu -profile={path}")
    path.rename(tmp_path / "moved.json")
    saved = tmp_path / "target.json"
    saved.write_text(tvm.ir.save_json(target))
    script = """
from pathlib import Path
import sys
import tvm
from tvm import relay
from tvm.flex.target import resolve
target=tvm.ir.load_json(Path(sys.argv[1]).read_text())
assert resolve(target).digest==sys.argv[2]
assert list(target.keys)==["flex_cpu","cpu"]
x=relay.var("x", shape=(1,3))
w=relay.var("w", shape=(2,3))
module=tvm.IRModule.from_expr(relay.nn.dense(x,w))
assert relay.build(module,target=target).get_lib().type_key=="llvm"
"""
    subprocess.run([sys.executable, "-c", script, str(saved), resolve(target).digest], check=True)
