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

"""Trace identity is verified before ranking and once more on a cold replay."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor
from tvm.flex.dispatch import space

from dispatch_fixtures import FLOAT, conv_graph

from compiler_fixtures import CPU, extract, fc, get_task, one_dense
from space_fixtures import choose, observation, option_target


def test_reject_foreign_branch_context_and_tampered_postproc(tmp_path):
    initial = extract(one_dense(), target=option_target(tmp_path / "providers"))
    study = space.create(initial, seed=13)
    ex = study.extraction
    a, b = [get_task(ex, "call0." + label) for label in ("i8_multi4", "unrolled")]
    ctx = study.for_task(b.id)
    candidate = choose(ctx, b.id)
    db = ms.database.MemoryDatabase()
    valid = observation(db, study, candidate, 9)
    wrong = observation(db, study, candidate, 1, task=a.id)
    wrong_context = observation(db, study, candidate, 2, context="elsewhere")
    sch = tvm.tir.Schedule(ctx.context.mod)
    candidate.trace.apply_to_schedule(sch, remove_postproc=False)
    sch.annotate(sch.get_block("root"), "flex.generator", "forged")
    forged = observation(db, study, candidate, 3, trace=sch.trace)
    before = [r.as_json() for r in db.get_all_tuning_records()]
    selection = fc.select(ex, [valid, wrong, wrong_context, forged], database=db)
    assert selection.assignments["call0"].record == valid.id
    assert "generator_branch" in selection.errors[wrong.id]
    assert "generator_context" in selection.errors[wrong_context.id]
    assert "generator_trace" in selection.errors[forged.id]
    fc.build(ex, selection, database=db)
    changed = space.create(initial, seed=14)
    with pytest.raises(ValueError, match="stale"):
        fc.build(changed.extraction, selection, database=db)
    assert before == [r.as_json() for r in db.get_all_tuning_records()]


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("variant", ["scalar", "i8_dot4", "i8_multi4"])
def test_dense_choice_executes_and_counts_once(kind, variant, tmp_path):
    study = space.create(extract(one_dense(), target=CPU.replace("llvm", kind)), seed=99)
    ex = study.extraction
    task = get_task(ex, "call0." + variant)
    context = study.for_task(task.id)
    cand = choose(context, task.id)
    db = ms.database.MemoryDatabase()
    obs = observation(db, study, cand, 3)
    assert obs.trial.context == context.id
    plan = fc.select(ex, [obs], database=db)
    assert not plan.errors and plan.result.estimate.total_us == pytest.approx(3)
    factory = fc.build(ex, plan, database=db)
    (row,) = factory.flex_manifest.invocations
    assert row.task == task.id and row.record == obs.id
    code = cand.mod.script()
    if task.kernel:
        assert "pragma_import_" + kind in code and "flex_uk_" in code
        assert "Tensorize" in obs.trial.trace
    else:
        assert "flex_uk_" not in code
    if kind == "c":
        lib = str(tmp_path / "dense.so")
        factory.export_library(lib, cc="gcc")
        factory = tvm.runtime.load_module(lib)
    graph = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    data = np.arange(24, dtype="int8").reshape(3, 8) - 9
    graph.run(x=data)
    np.testing.assert_array_equal(
        graph.get_output(0).numpy(),
        data.astype("int32") @ np.arange(32, dtype="int32").reshape(4, 8).T,
    )


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("price,winner,expected", [(0.5, "chain.YX", 7), (2, "chain.XX", 9)])
def test_pointwise_scalar_and_packed_outputs(kind, price, winner, expected, tmp_path):
    from test_dispatch_pointwise import choices, conv, run_layout

    mod = conv_graph()
    groups = choices(mod, ("XX", "YX"), kernels={("YX", 0): "f32_dot4"})
    base = extract(
        mod, target=CPU.replace("llvm", kind), groups=groups, conversion_us=price, numerical=FLOAT
    )
    study = space.create(base, seed=2)
    ex = study.extraction
    db = ms.database.MemoryDatabase()
    observations = {}
    for branch, costs in [("chain.XX", (5, 4)), ("chain.YX", (2, 4))]:
        for i, cost in enumerate(costs):
            task = get_task(ex, branch, i)
            if task.id not in observations:
                candidate = choose(study.for_task(task.id), task.id)
                observations[task.id] = observation(db, study, candidate, cost)
    selection = fc.select(ex, observations.values(), database=db)
    assert not selection.errors
    assert selection.result.estimate.total_us == pytest.approx(expected)
    assert selection.result.regions[0].winner == winner
    factory = fc.build(ex, selection, database=db)
    invocations = factory.flex_manifest.invocations
    assert {i.variant for i in invocations if i.call is not None} == {winner}
    edges = 2 if winner == "chain.YX" else 0
    assert sum(i.call is None for i in invocations) == edges
    if kind == "llvm":
        run_layout(factory, edges)
    else:
        path = str(tmp_path / "pointwise.so")
        factory.export_library(path, cc="gcc")
        rt = graph_executor.GraphModule(tvm.runtime.load_module(path)["default"](tvm.cpu()))
        x = np.arange(24, dtype="float32").reshape(1, 4, 2, 3) - 7
        rt.run(data=x)
        np.testing.assert_allclose(
            rt.get_output(0).numpy(), conv(conv(x, 4, 0), 8, 2), rtol=1e-5, atol=1e-6
        )


def test_generator_contract_and_decisions_are_mandatory():
    initial = extract(one_dense())
    study = space.create(initial, seed=10)
    ex = study.extraction
    action = get_task(ex, "call0.scalar")
    ctx = study.for_task(action.id)
    cand = choose(ctx, action.id)
    db = ms.database.MemoryDatabase()
    good = observation(db, study, cand, 8)
    (sample,) = cand.trace.decisions
    invalid = cand.trace.with_decision(sample, [1, 7], remove_postproc=False)
    bad = observation(db, study, cand, 1, trace=invalid)
    missing = tvm.tir.schedule.Trace(cand.trace.insts, {})
    incomplete = observation(db, study, cand, 2, trace=missing)
    forged = tvm.tir.Schedule(ctx.context.mod)
    forged.enter_postproc()
    bare = observation(db, study, cand, 3, trace=forged.trace)
    selection = fc.select(ex, [good, bad, incomplete, bare], database=db)
    assert selection.assignments["call0"].record == good.id
    assert "missing_decision" in selection.errors[incomplete.id]
    assert "generator_trace" in selection.errors[bad.id]
    assert "generator_trace" in selection.errors[bare.id]
    with pytest.raises(ValueError, match="generator"):
        fc.select(replace(ex, generation=replace(ex.generation, seed=3)), [good], database=db)
    with pytest.raises(ValueError, match="generator"):
        fc.select(replace(ex, generation=None), [good], database=db)

    original = get_task(initial, "call0.scalar")
    row = next(r for r in db.get_all_tuning_records() if r.trace.as_json() == cand.trace.as_json())
    mislabeled = fc.observe(initial, original.id, row, correct=True, launch_ok=True)
    refused = fc.select(initial, [mislabeled], database=db)
    assert "generator_context" in refused.errors[mislabeled.id]


def test_simple_and_unsupported_work_keep_fixed_and_identity_controls():
    from compiler_fixtures import native

    ex = space.prepare(extract(one_dense(m=1, n=1, k=4)), seed=16)
    assert not ex.search_tasks
    db = ms.database.MemoryDatabase()
    scalar = native(db, ex, get_task(ex, "call0.scalar"), 1)
    trivial = native(db, ex, get_task(ex, "call0.trivial"), 8)
    default = fc.observe(
        ex, get_task(ex, "call0.default").id, run_secs=[9e-6], correct=True, launch_ok=True
    )
    plan = fc.select(ex, [scalar, trivial, default], database=db)
    assert plan.errors == {scalar.id: ("generator_excluded",)}
    assert plan.assignments["call0"].record == trivial.id
    assert fc.build(ex, plan, database=db).flex_manifest.invocations[0].record == trivial.id


def test_mutating_a_completed_trace_preserves_its_branch_and_replays():
    study = space.create(
        extract(one_dense(m=12)), space.Config(row_tiles=(1, 3), unroll=()), seed=33
    )
    ex = study.extraction
    task = get_task(ex, "call0.i8_multi4")
    ctx = study.for_task(task.id)
    cand = choose(ctx, task.id)
    mutate = next(iter(ctx.context.space_generator.mutator_probs))
    changed = mutate.apply(cand.trace)
    assert changed and all(i.kind.name != "EnterPostproc" for i in changed.insts)
    sch = tvm.tir.Schedule(ctx.context.mod)
    changed.apply_to_schedule(sch, remove_postproc=False)
    report = ctx.process([sch])
    assert not report.rejected
    (selected,) = report.candidates
    assert selected.digest != cand.digest
    db = ms.database.MemoryDatabase()
    trials = [observation(db, study, cand, 8), observation(db, study, selected, 4)]
    result = fc.select(ex, trials, database=db)
    assert not result.errors
    assert result.assignments["call0"].record == trials[1].id
    assert result.scheduled[trials[1].id] == selected.digest


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_tampered_import_and_artifact_are_checked_before_registration(kind, monkeypatch):
    from tvm.flex.dispatch.space import postproc

    study = space.create(extract(one_dense(), target=CPU.replace("llvm", kind)), seed=71)
    ex = study.extraction
    task = get_task(ex, "call0.i8_multi4")
    candidate = choose(study.for_task(task.id), task.id)
    db = ms.database.MemoryDatabase()
    observation(db, study, candidate, 5)
    (record,) = db.get_all_tuning_records()
    observations = []
    for key in ("flex.artifact_digest", "pragma_import_" + kind):
        payload = record.as_json()
        inst = next(i for i in payload[0][0] if i[0] == "Annotate" and i[2] == [key])
        inst[1][1] = '"tampered"'
        forged = ms.database.TuningRecord.from_json(payload, record.workload)
        db.commit_tuning_record(forged)
        observations.append(fc.observe(ex, task.id, forged, correct=True, launch_ok=True))

    def unexpected(*args, **kwargs):
        pytest.fail("unvalidated payload reached registration")

    monkeypatch.setattr(postproc, "register", unexpected)
    audit = fc.select(ex, observations, database=db)
    assert audit.errors == {row.id: ("generator_trace",) for row in observations}
    assert not audit.scheduled
