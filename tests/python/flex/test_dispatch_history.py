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

"""Join synthetic provenance to actual MetaSchedule records without changing the database."""

from dataclasses import replace

import pytest
import tvm
from tvm import meta_schedule as ms

from compiler_fixtures import extract, fc, get_task, native, one_dense


def test_pre_filtering_and_native_record_integrity(monkeypatch):
    ex = extract(one_dense())
    task = get_task(ex, "call0.scalar")
    db = ms.database.MemoryDatabase()
    wrong = native(db, ex, task, 0.01, target="llvm")
    bad_abi = native(db, ex, task, 0.1, args=[])
    valid = native(db, ex, task, 3)
    records = [r.as_json() for r in db.get_all_tuning_records()]

    def forbidden(*args, **kwargs):
        pytest.fail("Top-k or database mutation before compatibility filtering")

    for name in ("commit_workload", "get_top_k", "commit_tuning_record", "query_tuning_record"):
        monkeypatch.setattr(ms.database.Database, name, forbidden)
    plan = fc.select(ex, [wrong, valid, bad_abi], database=db)
    assert plan.result.estimate.total_us == pytest.approx(3)
    assert plan.result.assignments["call0"].record == valid.id
    assert "target" in str(plan.errors[wrong.id]) and "argument" in str(plan.errors[bad_abi.id])
    assert fc.Selection.from_json(plan.to_json()).to_json() == plan.to_json()
    assert fc.select(ex, [bad_abi, wrong, valid], database=db).to_json() == plan.to_json()
    assert records == [r.as_json() for r in db.get_all_tuning_records()]


def test_replay_precedes_selection_and_strict_miss():
    ex = extract(one_dense())
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "call0.scalar")
    # A trace for the packed contraction cannot find its block in the scalar program.
    other = get_task(ex, "call0.i8_multi4")
    sch = tvm.tir.Schedule(ex.tasks[other.id].dispatched[0])
    sch.get_block("flex_packed_dense")
    sch.enter_postproc()
    wrong = native(db, ex, task, 1, trace=sch.trace)
    valid = native(db, ex, task, 4)
    plan = fc.select(ex, [wrong, valid], database=db)
    assert plan.result.assignments["call0"].record == valid.id
    assert "replay" in str(plan.errors[wrong.id])
    assert fc.select(ex, [wrong], database=db).result.estimate.total_us is None
    with pytest.raises(ValueError, match="missing|stale|reproduce"):
        fc.build(ex, plan, database=ms.database.MemoryDatabase())
    with pytest.raises(ValueError, match="incomplete|unresolved"):
        fc.build(ex, fc.select(ex, []))
    with pytest.raises(ValueError, match="stale|mismatch"):
        fc.build(extract(one_dense(), toolchain="other"), plan, database=db)


def test_wrong_program_and_false_timing_claims():
    ex = extract(one_dense())
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "call0.scalar")
    obs = native(db, ex, task, 6)
    for changes, code in (
        (dict(samples=(1e-8,)), "native_samples"),
        (dict(trace=("Other",)), "native_trace"),
        (dict(task_digest="another"), "task_digest"),
        (dict(snapshot=replace(obs.trial.snapshot, protocol="foreign")), "protocol"),
        (dict(launch_ok=False), "launch"),
        (dict(correct=False), "correctness"),
    ):
        altered = replace(obs, trial=replace(obs.trial, **changes))
        plan = fc.select(ex, [altered], database=db)
        assert plan.result.estimate.total_us is None
        assert code in plan.errors[obs.id]
    other = get_task(ex, "call0.i8_multi4")
    wrong = fc.observe(ex, other.id, db.get_all_tuning_records()[0], correct=True, launch_ok=True)
    assert "native_workload" in fc.select(ex, [wrong], database=db).errors[wrong.id]


def test_serial_kernel_and_identity_controls_require_the_declared_code():
    ex = extract(one_dense())
    db = ms.database.MemoryDatabase()
    scalar = get_task(ex, "call0.scalar")
    sch = tvm.tir.Schedule(ex.tasks[scalar.id].dispatched[0])
    block = sch.get_block("flex_dense")
    sch.parallel(sch.get_loops(block)[0])
    sch.enter_postproc()
    parallel = native(db, ex, scalar, 1, trace=sch.trace)
    scalar_tile = native(db, ex, get_task(ex, "call0.i8_multi4"), 2)
    nonidentity = native(db, ex, get_task(ex, "call0.trivial"), 3, unroll=True)
    plan = fc.select(ex, [parallel, scalar_tile, nonidentity], database=db)
    assert plan.result.estimate.total_us is None
    assert "serial" in str(plan.errors[parallel.id])
    assert "kernel" in str(plan.errors[scalar_tile.id])
    assert "nontrivial_trace" in plan.errors[nonidentity.id]


def test_fixed_control_has_no_native_dependency():
    ex = extract(one_dense())
    fixed = get_task(ex, "call0.default")
    obs = fc.observe(ex, fixed.id, run_secs=[1e-5, 1.2e-5], correct=True, launch_ok=True)
    assert fc.Observation.from_json(obs.to_json()) == obs
    plan = fc.select(ex, [obs])
    assert not plan.errors and not plan.scheduled
    assert plan.result.estimate.total_us == pytest.approx(11)
    assert "flex_packed_dense" in fc.build(ex, plan).get_graph_json()
    with pytest.raises(ValueError, match="fixed"):
        fc.observe(ex, fixed.id, object(), correct=True, launch_ok=True)
    with pytest.raises(ValueError, match="native"):
        fc.observe(
            ex, get_task(ex, "call0.scalar").id, run_secs=[1e-5], correct=True, launch_ok=True
        )


def test_runtime_executor_and_host_are_part_of_the_replay_contract():
    from tvm.relay.backend import Executor, Runtime
    from compiler_fixtures import CPU

    mod = one_dense()
    opts = dict(target="c -device=flex_cpu -profile=portable_crt", executor=Executor("aot"))
    base = extract(mod, runtime=Runtime("crt"), **opts)
    alternate = extract(mod, runtime=Runtime("crt", {"system-lib": True}), **opts)
    assert base.study != alternate.study
    fixed = get_task(base, "call0.default")
    obs = fc.observe(base, fixed.id, run_secs=[1e-6, 1e-6], correct=True, launch_ok=True)
    plan = fc.select(base, [obs])
    with pytest.raises(ValueError, match="stale"):
        fc.build(alternate, plan)
    initial = extract(mod, target=CPU)
    hosted = extract(mod, target=tvm.target.Target(CPU, host="llvm -mcpu=generic"))
    assert get_task(initial, "call0.scalar").abi != get_task(hosted, "call0.scalar").abi
    aot = extract(mod, target=CPU, executor=Executor("aot"))
    assert get_task(initial, "call0.scalar").abi != get_task(aot, "call0.scalar").abi
    tagged = mod.with_attr("executor", Executor("aot"))
    assert extract(tagged).study == aot.study


def test_fixed_control_verifies_the_final_native_computation():
    from tvm import relay

    ex = extract(one_dense())
    key = ("call0.default", "call0")
    primitive = ex._primitives[key]
    fn = primitive.function
    wrong = replace(
        primitive, function=relay.function.FunctionWithFields(fn, body=relay.negative(fn.body))
    )
    changed = replace(ex, _primitives={**ex._primitives, key: wrong})
    with pytest.raises((tvm.error.TVMError, ValueError), match="final primitive|TIR"):
        fc.build_default(changed)


def test_sampling_requires_all_decisions_and_preserves_postprocessing():
    ex = extract(one_dense())
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "call0.scalar")
    sch = tvm.tir.Schedule(ex.tasks[task.id].dispatched[0])
    block = sch.get_block("flex_dense")
    loop = sch.get_loops(block)[0]
    factors = sch.sample_perfect_tile(loop, n=2, max_innermost_factor=3, decision=[1, 3])
    _, inner = sch.split(loop, factors=factors)
    sch.enter_postproc()
    sch.unroll(inner)
    missing = tvm.tir.schedule.Trace(list(sch.trace.insts), {})
    early = native(db, ex, task, 1, trace=missing)
    valid = native(db, ex, task, 3, trace=sch.trace)
    plan = fc.select(ex, [early, valid], database=db)
    assert "missing_decision" in plan.errors[early.id]
    assert plan.assignments["call0"].record == valid.id
    factory = fc.build(ex, plan, database=db)
    symbol = factory.flex_manifest.invocations[0].symbol
    prim = next(iter(factory.function_metadata[symbol].tir_primfuncs.values()))
    nodes = []
    tvm.tir.stmt_functor.post_order_visit(prim.body, nodes.append)
    assert sum(isinstance(n, tvm.tir.BufferStore) for n in nodes) == 6
