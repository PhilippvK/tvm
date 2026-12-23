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


def test_pointwise_scalar_and_packed_outputs():
    from test_dispatch_pointwise import choices, run_layout

    mod = conv_graph()
    groups = choices(mod, ("YX",), kernels={("YX", 0): "f32_dot4"})
    base = extract(mod, groups=groups, conversion_us=0.5, numerical=FLOAT)
    study = space.create(base, seed=2)
    ex = study.extraction
    db = ms.database.MemoryDatabase()
    observations = []
    for i, cost in enumerate((2, 4)):
        t = get_task(ex, "chain.YX", i)
        candidate = choose(study.for_task(t.id), t.id)
        observations.append(observation(db, study, candidate, cost))
    selection = fc.select(ex, observations, database=db)
    assert selection.result.estimate.total_us == pytest.approx(7)
    run_layout(fc.build(ex, selection, database=db), 2)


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
