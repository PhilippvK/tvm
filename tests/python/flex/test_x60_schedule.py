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

"""Checked X60 panel scheduling, placement, export and native history."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms
from tvm.flex.dispatch import compiler as fc, Resources
from tvm.flex.intrin import x60
from compiler_fixtures import native

ALL = tuple(range(8))
SUB = ALL[:4]


def fixture(
    tmp_path,
    *,
    family="rvv",
    workers=SUB,
    widths=ALL,
    m=128,
    n=128,
    k=128,
    budget=1 << 20,
    tune=True,
):
    p = x60.Panel(family, 4, 16, 2)
    entry = x60.kernel(p, 1)
    profile = tmp_path / "panel.json"
    profile.write_text(x60.profile("muse_pi_pro", [entry]).to_json())
    spec = f"llvm -device=flex_cpu -profile={profile} -intrinsics={family} -mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v,+zvl256b -num-cores=8 -opt-level=3 -flex-rvv-vlen=256"
    a = relay.var("a", shape=(m, k), dtype="int8")
    b = relay.const(np.arange(n * k).astype("int8").reshape(n, k))
    mod = tvm.IRModule.from_expr(relay.Function([a], relay.nn.dense(a, b, out_dtype="int32")))
    deploy = fc.CPUDeployment(
        {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes={i: 32 for i in widths}
    )
    return fc.extract(
        mod,
        spec,
        protocol="x60-panel-v1",
        numerical="exact",
        toolchain="llvm22",
        resources=Resources("native", 8, budget, {"all": ALL, "ime": SUB}, True),
        deployment=deploy,
        call_cpu_ids={"call0": workers},
        tune_panels=tune,
    )


def task(ex):
    (single,) = ex.search_tasks
    return next(t for t in ex.study.tasks if t.id == single)


def invoked(factory):
    (only,) = factory.flex_manifest.invocations
    (prim,) = factory.function_metadata[only.symbol].tir_primfuncs.values()
    return only, prim


@pytest.mark.parametrize("family,cpus", [("rvv", ALL), ("ime1", SUB)])
def test_context_candidate_replay(tmp_path, family, cpus):
    ex = fixture(tmp_path, family=family, workers=cpus)
    t = task(ex)
    assert t.schedule == "panel" and t.use_meta_schedule
    assert t.execution.cpu_ids == cpus
    a = fc.PanelSchedule(2, 2, 2)
    b = fc.PanelSchedule(2, 2, 2, rows_first=True, cyclic=True, unroll=True)
    context = fc.panel_context(ex, t.id, [a, b], seed=23)
    assert isinstance(context, ms.TuneContext)
    s1, s2 = context.generate_design_space()
    assert not tvm.ir.structural_equal(s1.mod, s2.mod)
    assert "Parallel" in [str(i.kind.name) for i in s2.trace.insts]
    default = fc.build_default(ex)
    trivial = fc.build_trivial(ex)
    assert invoked(default)[0].task != invoked(trivial)[0].task
    assert tuple(map(int, invoked(trivial)[1].attrs["tir.cpu_affinity"])) == (0,)
    candidate = fc.build_panel_candidate(ex, t.id, s2)
    inv, prim = invoked(candidate)
    assert inv.task == t.id and inv.record is None
    assert tuple(map(int, prim.attrs["tir.cpu_affinity"])) == cpus
    # Relay has already expanded the two-column unrolled loop in this metadata.
    assert "T.parallel" in prim.script() and "T.unroll" in s2.mod.script()
    assert prim.script().count("T.call_extern(") == 2 + int(family == "ime1")
    assert "runtime.BindCPUGroup" in candidate.get_lib().get_source("ll")
    assert candidate.flex_objects == default.flex_objects
    obj = tmp_path / "candidate.o"
    candidate.get_lib().save(str(obj))
    path = tmp_path / "database"
    path.mkdir()
    db = ms.database.JSONDatabase(work_dir=str(path))
    obs = [native(db, ex, t, 2, trace=s1.trace), native(db, ex, t, 1, trace=s2.trace)]
    good = fc.select(ex, obs, database=db)
    assert not good.errors
    assert good.result.assignments["call0"].record == obs[1].id
    saved = fc.Selection.from_json(good.to_json())
    restored = fc.build(ex, saved, database=str(path))
    assert invoked(restored)[0].record == obs[1].id
    assert tvm.ir.structural_equal(invoked(restored)[1], prim)
    restored.get_lib().save(str(tmp_path / "restored.o"))
    assert obj.read_bytes() == (tmp_path / "restored.o").read_bytes()
    assert np.array_equal(candidate.get_params()["p0"].numpy(), restored.get_params()["p0"].numpy())


def test_placement_bound_to_task_and_trace(tmp_path):
    four = fixture(tmp_path)
    eight = fixture(tmp_path, workers=ALL)
    assert task(four).id != task(eight).id
    (s,) = fc.panel_context(
        four, task(four).id, [fc.PanelSchedule(2, 2, 2)]
    ).generate_design_space()
    with pytest.raises(ValueError):
        fc.build_panel_candidate(eight, task(eight).id, s)
    with pytest.raises(ValueError):
        fc.build_panel_candidate(replace(four, call_cpu_ids={"call0": ALL}), task(four).id, s)
    with pytest.raises(ValueError):
        fixture(tmp_path, family="ime1", workers=ALL)
    with pytest.raises(ValueError):
        fixture(tmp_path, widths=SUB)
    with pytest.raises(ValueError):
        fixture(tmp_path, family="ime1", budget=0)
    ex = fixture(tmp_path, tune=False)
    assert not ex.search_tasks
    with pytest.raises(ValueError):
        fc.build_trivial(ex)


@pytest.mark.parametrize(
    "knobs", [(0, 1, 1), (True, 1, 1), (3, 1, 1), (4, 7, 1), (2, 2, 8), (32, 1, 1)]
)
def test_no_tails_or_idle_workers(tmp_path, knobs):
    ex = fixture(tmp_path)
    with pytest.raises(ValueError):
        fc.panel_context(ex, task(ex).id, [fc.PanelSchedule(*knobs)]).generate_design_space()


def test_stale_trace_and_failed_measurements(tmp_path):
    ex = fixture(tmp_path)
    t = task(ex)
    (s,) = fc.panel_context(ex, t.id, [fc.PanelSchedule(2, 2, 2)]).generate_design_space()
    db = ms.database.MemoryDatabase()
    good = native(db, ex, t, 9, trace=s.trace)
    bad = native(db, ex, t, 0.2)
    bad_arithmetic = replace(good, trial=replace(good.trial, id="wrong", correct=False))
    bad_launch = replace(good, trial=replace(good.trial, id="launch", launch_ok=False))
    # An in-memory record holds the actual trace object. Tamper with a separate schedule.
    s = s.copy()
    s.annotate(s.get_block("flex_packed_dense"), "tampered", 1)
    with pytest.raises(ValueError):
        fc.build_panel_candidate(ex, t.id, s)
    stale = native(db, ex, t, 0.01, trace=s.trace)
    plan = fc.select(ex, [good, bad, stale, bad_arithmetic, bad_launch], database=db)
    assert set(plan.errors) == {bad.id, stale.id, "wrong", "launch"}
    assert plan.result.assignments["call0"].record == good.id


def test_ime_scratch_per_worker_and_identity(tmp_path):
    ex = fixture(tmp_path, family="ime1", budget=4 * 128 * 4)
    t = task(ex)
    assert t.private_bytes == 4 * 128
    with pytest.raises(ValueError, match="scratch"):
        fc.panel_context(ex, t.id, [fc.PanelSchedule(2)])
    with pytest.raises(ValueError, match="distinct"):
        fc.panel_context(ex, t.id, [fc.PanelSchedule(), fc.PanelSchedule()])
    (identity,) = (t for t in ex.study.tasks if t.schedule == "identity")
    db = ms.database.MemoryDatabase()
    control = native(db, ex, identity, 5)
    plan = fc.select(ex, [control], database=db)
    assert not plan.errors
    rebuilt = fc.build(ex, plan, database=db)
    assert tvm.ir.structural_equal(invoked(rebuilt)[1], invoked(fc.build_trivial(ex))[1])
    with pytest.raises(ValueError, match="VLEN"):
        fc.build_default(replace(ex, deployment=replace(ex.deployment, cpu_vector_bytes={})))
