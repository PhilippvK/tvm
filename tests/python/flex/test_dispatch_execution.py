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

"""Execution budgets, placement evidence and separate launch costs on synthetic CPU teams."""

from dataclasses import replace
import json

import pytest
from tvm import relay
import tvm
from tvm.flex import dispatch as d
from tvm.flex.target import load_profile, plan_execution

from dispatch_fixtures import assessment, candidate, region, snapshot, task, trial


def single(target, runtime=None):
    x = relay.var("data", shape=(3, 8), dtype="int8")
    w = relay.var("w", shape=(4, 8), dtype="int8")
    return assessment(
        tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32")), target, runtime
    )


def compare(a, t, available, **record):
    r = region(a, "one", "call0")
    study = d.Study(snapshot(a, resources=available), (r,), (t,), (candidate(r, t),))
    return d.select(a, study, [trial(study, t, 4, **record)])


def test_two_worker_crt_and_launch(tmp_path):
    profile = load_profile("portable_crt").to_dict()
    profile["name"] = "dual_fixture"
    profile["core"]["count"] = 2
    profile["runtimes"][0]["threading"] = "external"
    path = tmp_path / "dual.json"
    path.write_text(json.dumps(profile))
    a = single(f"c -device=flex_cpu -profile={path} -num-cores=2", "crt")
    room = d.Resources("paired-adapter", 2, 128)
    serial = task(a, "serial", "call0")
    assert compare(a, serial, room).estimate.total_us == 4
    pair = task(
        a,
        "pair",
        "call0",
        execution=plan_execution(a.resolution),
        scratch_bytes=32,
        private_bytes=48,
    )
    assert pair.execution.threads == 2
    assert compare(a, pair, room).estimate.total_us == 4
    assert compare(a, pair, room, launch_ok=False).estimate.total_us is None
    extra = replace(pair, launch_included=False, launch_us=1.5)
    assert compare(a, extra, room).estimate.total_us == 5.5
    with pytest.raises(ValueError, match="launch"):
        replace(pair, launch_us=1)
    for t, resources, expected in (
        (replace(pair, launch_included=False), room, "launch_cost"),
        (pair, replace(room, workers=1), "worker_capacity"),
        (pair, replace(room, scratch_bytes=127), "scratch"),
        (
            replace(pair, execution=replace(pair.execution, threads=3)),
            replace(room, workers=4),
            "threads",
        ),
    ):
        result = compare(a, t, resources)
        assert result.estimate.total_us is None
        assert expected in str(result.regions[0].candidates[0].reasons)
    wrong = compare(a, pair, room, placement=serial.execution)
    assert not wrong.estimate.total_us
    assert "placement" in wrong.trials[0].reasons


def test_restricted_pin_map_is_not_a_core_count():
    # Physical IDs and measurements are invented. The task only tests the group contract.
    a = single("llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=ime1,rvv -num-cores=8")
    ids = {"all": (11, 5, 6, 8, 2, 1, 3, 10), "ime": (5, 8, 1, 10)}
    room = d.Resources("pinned-pool", 8, 4096, topology=ids, pinning=True)
    for family, threads in (("ime1", 4), ("rvv", 8)):
        plan = plan_execution(a.resolution, family=family, topology=ids, pinning_supported=True)
        assert plan.threads == threads
        t = task(a, family, "call0", execution=plan)
        assert compare(a, t, room).estimate.total_us == 4
        wrong = replace(plan, cpu_ids=tuple(reversed(plan.cpu_ids)))
        assert compare(a, t, room, placement=wrong).estimate.total_us is None
        for resources in (replace(room, pinning=False), replace(room, topology={})):
            assert compare(a, t, resources).estimate.total_us is None
        forged = replace(t, execution=wrong)
        assert compare(a, forged, room).estimate.total_us is None


def test_unconditional_and_variant_charges():
    a = single("llvm -device=flex_cpu -profile=host_scalar")
    t = task(a, "t", "call0")
    r = region(a, "r", "call0", executions=2)
    copy = d.Charge("copy-in", "copy", 1, count=2)
    sync = d.Charge("barrier", "sync", None, included=True)
    switch = d.Charge("pool", "switch", 3)
    v = candidate(r, t, charges=(sync, copy))
    st = d.Study(snapshot(a), (r,), (t,), (v,), shared=(switch,))
    records = [trial(st, t, 5)]
    assert d.select(a, st, records).estimate.total_us == 17
    missing = d.select(a, replace(st, shared=(replace(switch, us=None),)), records)
    assert missing.estimate.total_us is None and missing.estimate.known_us == 14
    assert "pool" in str(missing.estimate.unresolved)
    with pytest.raises(ValueError, match="duplicate"):
        replace(v, charges=(copy, copy))
    with pytest.raises(ValueError, match="shared"):
        replace(st, shared=(copy,))
    with pytest.raises(ValueError, match="cost"):
        replace(sync, us=1)
    with pytest.raises(ValueError, match="count"):
        replace(copy, count=0)
