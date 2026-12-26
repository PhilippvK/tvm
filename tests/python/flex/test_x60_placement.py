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

"""Host-only placement, measurement contracts and joint X60 dispatch."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms
from tvm.flex.dispatch import compiler as fc, Resources
from tvm.flex.intrin import x60


ALL = tuple(range(8))
SUB = ALL[:4]
RV4 = ("rvv", SUB)
RV8 = ("rvv", ALL)
IME = ("ime1", SUB)
CONTRACTS = (RV4, RV8, IME)


def pair(n=32):
    """Two equal shapes with different constant operands and a repeated output."""
    x = relay.var("x", shape=(n, n), dtype="int8")
    w = np.arange(n * n, dtype=np.int8).reshape(n, n)
    a = relay.nn.dense(x, relay.const(w), out_dtype="int32")
    view = relay.transpose(relay.cast(a, "int8"))
    b = relay.nn.dense(view, relay.const(w + 1), out_dtype="int32")
    return tvm.IRModule.from_expr(relay.Tuple([a, b, a]))


def extract(path, *, timing="separate", options=None, mod=None, **changes):
    entries = {
        family: x60.kernel(x60.Panel(family, 4, 16, 2), i)
        for i, family in enumerate(("rvv", "ime1"), 1)
    }
    profile = path / "placement.json"
    profile.write_text(x60.profile("muse_pi_pro", list(entries.values())).to_json())
    spec = (
        f"llvm -device=flex_cpu -profile={profile} -intrinsics=rvv,ime1 -mabi=lp64d "
        "-mattr=+m,+a,+f,+d,+c,+v,+zvl256b -num-cores=8 -opt-level=3 -flex-rvv-vlen=256"
    )
    sites = {"call0": CONTRACTS, "call3": CONTRACTS} if options is None else options
    kwargs = dict(
        protocol="placement-v1",
        numerical="exact",
        toolchain="llvm22",
        resources=Resources("native", 8, 1 << 20, {"all": ALL, "ime": SUB}, True),
        deployment=fc.CPUDeployment(
            {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes={i: 32 for i in ALL}
        ),
        per_call={
            name: tuple(
                fc.Implementation(entries[family].id, cpu_ids=ids) for family, ids in choices
            )
            for name, choices in sites.items()
        },
        tune_panels=True,
        affinity_timing=timing,
    )
    return fc.extract(pair() if mod is None else mod, spec, **{**kwargs, **changes})


def choices(ex, name, mode="panel"):
    tasks = {t.id: t for t in ex.study.tasks}
    site = {link.task for link in ex.links if link.calls == (name,)}
    return {
        (t.execution.family, t.execution.cpu_ids): t
        for t in (tasks[key] for key in site)
        if t.schedule == mode
    }


def test_three_contracts_per_dense(tmp_path):
    ex = extract(tmp_path)
    assert len(ex.search_tasks) == 6
    assert not ex.edge_tasks
    assert len(ex.assessment.report.outputs) == 3
    for name in ("call0", "call3"):
        options = choices(ex, name)
        assert set(options) == set(CONTRACTS)
        assert options[RV4].tir == options[RV8].tir
        assert options[RV4].digest != options[RV8].digest
        for (family, ids), t in options.items():
            assert t.id in ex.search_tasks
            assert t.execution.threads == len(ids)
            assert t.options["affinity_timing"] == "separate"
            assert t.packing == "NK-nk"
            assert t.execution.group == ("ime" if family == "ime1" else "all")
            assert not t.options.get("caller_only")
            (schedule,) = fc.panel_context(ex, t.id, [fc.PanelSchedule()]).generate_design_space()
            assert "Parallel" in {i.kind.name for i in schedule.trace.insts}
    for name in ("call1", "call2"):
        (t,) = choices(ex, name, "fixed").values()
        assert t.options["caller_only"] and t.execution.cpu_ids == (0,)
        assert not t.use_meta_schedule
    assert not set(ex.search_tasks) & set(extract(tmp_path, timing="inclusive").search_tasks)


def test_placement_boundaries(tmp_path):
    with pytest.raises(ValueError, match="CPU|eligible"):
        extract(tmp_path, options={"call0": [("ime1", ALL)]})
    with pytest.raises(ValueError, match="caller"):
        extract(tmp_path, options={"call0": [("rvv", (1, 0, 2, 3))]})
    for ids in [(), (2, 2), (-1,), (True,)]:
        with pytest.raises(ValueError, match="CPU|integer|int"):
            fc.Implementation("kernel", cpu_ids=ids)
    with pytest.raises(ValueError, match="kernel"):
        fc.Implementation(cpu_ids=SUB)
    with pytest.raises(ValueError, match="affinity_timing"):
        extract(tmp_path, timing=None)
    with pytest.raises(ValueError, match="call_cpu_ids"):
        extract(tmp_path, call_cpu_ids={"call0": ALL})
    with pytest.raises(ValueError, match="panel"):
        extract(tmp_path, tune_panels=False)
    with pytest.raises(ValueError, match="deployment"):
        extract(tmp_path, deployment=None, tune_panels=False, timing=None)
    with pytest.raises(ValueError, match="panel|dense"):
        extract(tmp_path, options={"call1": [RV4]})
    with pytest.raises(ValueError, match="panel|dense"):
        extract(tmp_path, options={})


def panel_record(db, ex, task, cost, *, incoming=None):
    (sch,) = fc.panel_context(ex, task.id, [fc.PanelSchedule()]).generate_design_space()
    mod = ex.tasks[task.id].dispatched[0]
    record = ms.database.TuningRecord(
        sch.trace,
        db.commit_workload(mod),
        [cost * 1e-6] * 2,
        ex.target,
        ms.arg_info.ArgInfo.from_prim_func(mod["main"]),
    )
    db.commit_tuning_record(record)
    return fc.observe(ex, task.id, record, correct=True, launch_ok=True, incoming=incoming)


def conversions(ex):
    observations = []
    for name, price in (("call1", 2), ("call2", 3)):
        (task,) = choices(ex, name, "fixed").values()
        observations.append(
            fc.observe(ex, task.id, run_secs=[price * 1e-6], correct=True, launch_ok=True)
        )
    return observations


def transition(ex, a, b, us=2):
    return fc.observe_transition(
        ex,
        a and a.id,
        b and b.id,
        run_secs=[(us - 0.25) * 1e-6, (us + 0.25) * 1e-6],
        affinity_ok=True,
    )


def measured_pair(ex, db):
    a, b = choices(ex, "call0"), choices(ex, "call3")
    obs = conversions(ex)
    obs += [panel_record(db, ex, a[k], cost) for k, cost in zip(CONTRACTS, (4, 1, 5))]
    obs += [panel_record(db, ex, b[k], cost) for k, cost in zip(CONTRACTS, (4, 6, 1))]
    cheap = panel_record(db, ex, a[IME], 0.125)
    bad = replace(cheap.trial.placement, threads=8, cpu_ids=ALL)
    obs.append(replace(cheap, trial=replace(cheap.trial, placement=bad)))
    rows = [transition(ex, None, t) for t in a.values()]
    rows += [transition(ex, t, None) for t in b.values()]
    rows += [transition(ex, a[i], b[j], 1 if i == j else 9) for i in CONTRACTS for j in CONTRACTS]
    return a, b, obs, rows


def test_joint_selection_and_rejected_ime(tmp_path):
    ex, db = extract(tmp_path), ms.database.MemoryDatabase()
    a, b, obs, rows = measured_pair(ex, db)
    graph = fc.select_graph(ex, obs, database=db, transitions=rows)
    assert graph.total_us == pytest.approx(16)
    assert graph.plan.result.estimate.total_us == graph.total_us
    assert "placement" in graph.plan.errors[obs[-1].id]
    assert len(graph.calls) == 4 and len(graph.charges) == 3
    assert sum(graph.charges.values()) == pytest.approx(5)
    assert graph.calls["call0"].task == a[IME].id
    assert graph.calls["call3"].task == b[IME].id
    assert graph.calls["call0"].record == obs[4].id
    assert graph.calls["call3"].record == obs[7].id
    assert graph.calls["call0"].execution.cpu_ids == SUB
    assert graph.calls["call3"].execution.cpu_ids == SUB
    assert graph.calls["call1"].execution.cpu_ids == (0,)
    keys = [graph.plan.assignments[name].packing_key for name in ("call0", "call3")]
    assert all(keys) and len(set(keys)) == 2
    assert fc.GraphSelection.from_json(graph.to_json()) == graph
    assert graph == fc.select_graph(ex, obs, database=db, transitions=reversed(rows))


def test_unpriced_switch_entry_and_reset(tmp_path):
    ex, db = extract(tmp_path), ms.database.MemoryDatabase()
    a, b = choices(ex, "call0")[RV8], choices(ex, "call3")[IME]
    obs = [*conversions(ex), panel_record(db, ex, a, 1), panel_record(db, ex, b, 1)]
    rows = [transition(ex, None, a), transition(ex, a, b), transition(ex, b, None)]
    for i, site in enumerate(("call0", "call3", "outputs")):
        with pytest.raises(ValueError, match="no route at " + site + ".*unpriced"):
            fc.select_graph(ex, obs, database=db, transitions=rows[:i] + rows[i + 1 :])
    with pytest.raises(ValueError, match="switch_us"):
        fc.select_graph(ex, obs, database=db, switch_us=0.5)
    with pytest.raises(ValueError, match="Transition"):
        fc.select_graph(ex, obs, database=db, transitions=[0.01])
    with pytest.raises(ValueError, match="explicit"):
        fc.select_graph(ex, obs, database=db, conversion_us=0, transitions=rows)
    with pytest.raises(ValueError, match="duplicate"):
        fc.select_graph(ex, obs, database=db, transitions=rows + [rows[0]])
    with pytest.raises(ValueError, match="stale"):
        fc.select_graph(
            ex, obs, database=db, transitions=[replace(rows[0], design="old"), *rows[1:]]
        )
    with pytest.raises(ValueError, match="affinity"):
        fc.observe_transition(ex, a.id, b.id, run_secs=[1e-6], affinity_ok=False)
    for invalid in [[], [0], [-1], [1e10], [float("inf")], [float("nan")]]:
        with pytest.raises(ValueError):
            fc.observe_transition(ex, a.id, b.id, run_secs=invalid, affinity_ok=True)
    with pytest.raises(ValueError, match="caller"):
        transition(ex, a, next(iter(choices(ex, "call1", "fixed").values())))
    graph = fc.select_graph(ex, obs, database=db, transitions=rows)
    with pytest.raises(ValueError, match="disagree"):
        replace(graph.prices, switches={k: 0.01 for k in graph.prices.switches})
    assert graph.total_us == pytest.approx(13)
    assert fc.Transition.from_json(rows[0].to_json()) == rows[0]
    assert set(graph.charges) == {
        "call0:unbound->all/8/0,1,2,3,4,5,6,7",
        "call3:all/8/0,1,2,3,4,5,6,7->ime/4/0,1,2,3",
        "outputs:ime/4/0,1,2,3->unbound",
    }


def test_inclusive_records_are_predecessor_specific(tmp_path):
    ex, db = extract(tmp_path, timing="inclusive"), ms.database.MemoryDatabase()
    a, b = choices(ex, "call0"), choices(ex, "call3")
    with pytest.raises(ValueError, match="incoming"):
        panel_record(db, ex, a[RV8], 1)
    first = panel_record(db, ex, a[RV8], 1, incoming=fc.UNBOUND)
    incompatible = panel_record(db, ex, b[IME], 1, incoming=a[IME].id)
    final = panel_record(db, ex, b[IME], 6, incoming=a[RV8].id)
    obs = [*conversions(ex), first, incompatible]
    rows = [transition(ex, b[IME], None)]
    with pytest.raises(ValueError, match="no route at call3.*incoming"):
        fc.select_graph(ex, obs, database=db, transitions=rows)
    with pytest.raises(ValueError, match="inclusive"):
        transition(ex, a[RV8], b[IME])
    obs.append(final)
    chosen = fc.select_graph(ex, obs, database=db, transitions=rows)
    assert chosen.total_us == pytest.approx(14)
    assert chosen.calls["call3"].record == final.id
    assert len(chosen.charges) == 1
    assert sum(chosen.charges.values()) == pytest.approx(2)
    (variant,) = chosen.plan.result.study.variants
    assert [(c.included, c.us) for c in variant.charges] == [
        (True, None),
        (True, None),
        (False, pytest.approx(2)),
    ]
    assert fc.GraphSelection.from_json(chosen.to_json()) == chosen
