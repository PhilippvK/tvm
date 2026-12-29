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

"""Mixed scalar and packed choices on two physical layouts. No target access."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, relay
from tvm.flex.dispatch import compiler as fc, space, tuning

from compiler_fixtures import extract, get_task, native, one_dense
from planning_fixtures import submit_fake


CPU = "llvm -device=flex_cpu -profile=host_scalar -num-cores=1"
PACKED = CPU + " -intrinsics=portable_multi_dotp,portable_dotp"
SMALL = space.Config(rules=("serial",), orders=("mn",))


def chain(n=32, offset=0):
    """Two equal dense shapes, different weights and a shared graph output."""
    x = relay.var("x", shape=(n, n), dtype="int8")
    w = np.arange(n * n, dtype=np.int8).reshape(n, n)
    first = relay.nn.dense(x, relay.const(w + offset), out_dtype="int32")
    view = relay.transpose(relay.cast(first, "int8"))
    second = relay.nn.dense(view, relay.const(w + 1), out_dtype="int32")
    return tvm.IRModule.from_expr(relay.Tuple([first, second, first]))


def mixed(*, budget=48, seed=13, offset=0):
    return tuning.create(
        extract(chain(offset=offset), target=PACKED),
        config=replace(SMALL, rules=("serial", "llvm")),
        budget=budget,
        seed=seed,
    )


def test_physical_costs_and_incompatible_fast_history():
    planner = tuning.create(extract(chain(), target=PACKED), config=SMALL, budget=6, seed=13)
    ex = planner.extraction
    db = ms.database.MemoryDatabase()
    controls = []
    for i, cost in enumerate((30, 2, 4, 30)):
        fixed = get_task(ex, f"call{i}.default")
        ident = get_task(ex, f"call{i}.trivial")
        controls += [
            fc.observe(ex, fixed.id, run_secs=[cost * 1e-6], correct=True, launch_ok=True),
            native(db, ex, ident, cost + 1),
        ]
    ledger = planner.start()
    prices = {"call0.i8_multi4": 3, "call3.scalar": 5}
    callers = {link.task: link.variant for link in ex.links}
    for p in planner.plan.initial:
        ledger = submit_fake(planner, ledger, db, cost=prices.get(callers[p.task], 20))
    assert len(ledger.attempts) == 6
    wrong = native(db, ex, get_task(ex, "call3.trivial"), 0.1, target=CPU)
    report = planner.report(ledger, database=db, observations=[*controls, wrong])
    assert "native_target" in report.selection.errors[wrong.id]
    result = report.selection.result
    assert {r.winner for r in result.regions} == {
        "call0.i8_multi4",
        "call1.default",
        "call2.default",
        "call3.scalar",
    }
    assert len(result.assignments) == 4
    assert result.tasks_for("call0")[0].packing == "NK-nk"
    assert result.tasks_for("call3")[0].packing is None
    assert result.estimate.total_us == pytest.approx(3 + 2 + 4 + 5)
    assert report.progress.submitted == 6 and report.progress.remaining == 0
    missing = planner.report(ledger, database=db, observations=controls[:4] + controls[6:])
    assert missing.selection.result.estimate.total_us is None
    # Marginal value is the complete re-optimized estimate without these trials.
    # An inadmissible 0.1 us observation can never become the replacement.
    from tvm.flex.dispatch.tuning.insights import marginal_us

    ids = {result.assignments[key].record for key in ("call0", "call3")}
    assert marginal_us(result, ids) == pytest.approx((20 - 3) + (20 - 5))
    assert marginal_us(result, {wrong.id}) == 0
    assert marginal_us(missing.selection.result, ids) is None
    assert marginal_us(result, {result.assignments["call1"].record}) == pytest.approx(1)
    assert marginal_us(result, {o.id for o in controls}) is None
    assert "search_view" not in report.to_dict()


def test_separate_native_streams_and_one_global_cap():
    from tvm.flex.dispatch.tuning import evolution

    planner = mixed(budget=5)
    streams = evolution.streams(planner)
    assert len(streams) == 2
    assert {s.task for s in streams} == {
        get_task(planner.extraction, f"call{i}.scalar").id for i in (0, 3)
    }
    assert len({s.seed for s in streams}) == 2
    assert len({s.context for s in streams}) == 2
    assert streams == evolution.streams(mixed(budget=5))
    assert streams != evolution.streams(mixed(budget=5, seed=14))
    assert streams != evolution.streams(mixed(budget=5, offset=1))
    assert not evolution.streams(
        tuning.create(extract(chain(), target=PACKED), config=SMALL, budget=5, seed=13)
    )
    assert len(planner.plan.candidates) == 6
    assert planner.report().progress.submitted == 0
    assert planner.report().selection.result.estimate.total_us is None
    assert planner.plan == tuning.Plan.from_json(planner.plan.to_json())


@pytest.mark.parametrize(
    "machine",
    [
        PACKED.replace("=1 ", "=4 "),
        PACKED.replace("llvm", "c"),
        CPU.replace("host_scalar", "spacemit_k1"),
    ],
)
def test_unmeasurable_target_cannot_silently_change_worker_or_backend(machine):
    with pytest.raises(ValueError, match="LLVM|core|worker|serial target|host CPU"):
        tuning.create(
            extract(one_dense(), target=machine),
            config=replace(SMALL, rules=("serial", "llvm")),
            budget=32,
            seed=13,
        )


def test_ordinary_native_ask_tell_preserves_random_state_and_checked_samples():
    import random
    import sys

    from tvm.flex.dispatch.tuning import evolution
    from tvm.flex.dispatch.tuning.llvm import Native

    # An ordinary context is private even if another layer has the same TIR.
    planner = mixed()
    first, second = evolution.streams(planner)
    before = np.random.get_state()
    py_state = random.getstate()

    def run(stream):
        with Native(planner, stream) as native:
            assert len(native.db) == native.trained == 0
            assert not native.learned
            one = native.ask()
            assert 2 <= len(one) <= evolution.BATCH
            with pytest.raises(ValueError, match="pending"):
                native.ask()
            with pytest.raises(ValueError, match="positive"):
                native.tell({0: (0.0,)})
            native.tell({0: (0.012, 0.011)})
            assert len(native.db) == native.trained == 1
            two = native.ask()
            return [c.sch.trace.as_json() for c in (*one, *two)]

    first_trace = run(first)
    assert first_trace == run(first)
    assert first_trace != run(second)
    assert "xgboost" in sys.modules
    assert random.getstate() == py_state
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_native_plan_only_is_lazy_and_versioned(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("offline planning started a learned model")

    monkeypatch.setattr(ms.cost_model, "XGBModel", forbidden)
    planner = mixed()
    assert not planner.plan.search.rounds
    assert planner.plan.search.compiler
    assert planner.plan.search.batch_size == 16
    assert planner.plan.search.warmup == 100
    assert planner.plan.search == mixed().plan.search
    pending = planner.report()
    assert len(pending.search_view.branches) == 8
    assert sum(r.admitted for r in pending.search_view.branches) == 6
    assert [r.phase for r in pending.search_view.branches if r.strategy == "llvm"] == [
        "planned"
    ] * 2
    assert pending.search_view.last_trial is None
    assert "populations start with live tuning" in pending.render()
    fixed = tuning.create(extract(chain(), target=PACKED), config=SMALL, budget=48, seed=13)
    assert "search" not in fixed.plan.to_dict()
    assert fixed.plan.id != planner.plan.id


def test_feedback_and_restore_ledger_orders_and_rejections(tmp_path):
    from tvm.flex.dispatch.tuning.adaptive import Engine, project
    from tvm.flex.dispatch.tuning.evolution import BATCH

    base = mixed(budget=8)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    with Engine(base) as engine:
        planner, ledger = engine.advance(base, base.start())
        assert len(planner.plan.search.rounds) == 1
        spec = planner.plan.initial
        assert {p.rule for p in spec} == {"serial", "llvm"}
        assert len(spec) == len({p.id for p in spec}) == 8
        assert {p.task for p in spec} == set(planner.extraction.search_tasks)
        assert all(p.rule == "llvm" for p in spec[:2])
        assert all(len(b.draws) <= BATCH for b in planner.plan.search.rounds[0])
        ledger = submit_fake(planner, ledger, db, correct=False)
        assert ledger.attempts[-1].status == "failed"
        ledger = submit_fake(planner, ledger, db, cost=1.5)
        assert ledger.attempts[-1].status == "completed", ledger.attempts[-1].reasons
        ledger = submit_fake(planner, ledger, db)
        active = planner.submit(ledger)
        pending = planner.report(active, database=tmp_path)
        assert pending.progress.submitted == 4 and pending.progress.failed == 1
        assert pending.progress.generated >= pending.progress.eligible > 8
        assert pending.progress.eligible == len(planner.plan.candidates)
        assert not pending.selection.errors
        assert pending.selection.result.estimate.total_us is None
        with pytest.raises(ValueError, match="unfinished"):
            engine.advance(planner, active)
    read = tuning.Report.from_json(pending.to_json())
    saved = project(base, read)
    assert saved.resume(read, database=tmp_path) == active
    with Engine(base) as engine:
        rebound = engine.recover(read, database=tmp_path)
        assert rebound.plan == planner.plan
        assert set(rebound.candidates) == set(planner.candidates)
        assert rebound.pending(active) == planner.pending(active)
    with pytest.raises(ValueError, match="stale|changed"):
        project(mixed(seed=2, budget=8), read)
    with pytest.raises(ValueError, match="stale|changed"):
        project(mixed(budget=8, offset=2), read)
    wrong = replace(read.plan, search=replace(read.plan.search, compiler="other"))
    with pytest.raises(ValueError, match="stale|changed"):
        project(base, replace(read, plan=wrong))


def test_unapproved_trace_and_foreign_annotation_are_rejected():
    from tvm.flex.dispatch.tuning.evolution import trace_issue

    assert trace_issue([["EnterPostproc", [], [], []]])
    assert trace_issue([["Annotate", ["b", "code"], ["pragma_import_c"], []]])
    assert trace_issue([["Annotate", ["b", "code"], ["pragma_import_llvm"], []]])
    assert trace_issue([["TransformLayout", [], [], []]])
    assert trace_issue([["Tensorize", [], [], []]])


def test_feedback_restart_budget_and_mixed_lowering(tmp_path, monkeypatch):
    """Fixed timing oracle. Build the actual selected branches and check all three outputs."""
    from tvm.contrib import graph_executor
    from tvm.flex.dispatch.tuning import host, local

    # Shorten this test only. The real host example uses the unmodified stock strategy.
    strategy = ms.search_strategy.EvolutionarySearch
    monkeypatch.setattr(
        ms.search_strategy,
        "EvolutionarySearch",
        lambda: strategy(population_size=48, init_min_unmeasured=16, genetic_num_iters=1),
    )

    class Clock:
        def __init__(self, ex, directory, options):
            self.owners = {link.task: link.variant for link in ex.links}
            self.options = options

        def build(self, task, mod):
            if self.owners[task] == "call3.i8_dot4":
                raise ValueError("deliberate failed implementation")
            self.tiled = any(x in mod.script() for x in ("T.parallel", "T.vectorized", "SSRSRS"))
            return "timing-fixture"

        def measure(self, task, path):
            name = self.owners[task]
            cost = {"call3.i8_multi4": 2, "call1.default": 4, "call2.default": 8}.get(name, 20)
            if name == "call0.scalar" and self.tiled:
                cost = 1
            return [cost * 1e-6] * self.options.repeat

        def close(self):
            pass

    monkeypatch.setattr(host, "Worker", Clock)
    # Freeze diagnostic effort as well as operator latency, including fixed controls.
    monkeypatch.setattr(host, "elapsed", lambda _: 38.0)
    full, part, resumed = (tmp_path / d for d in ("full", "part", "resumed"))
    planner = mixed(budget=42)
    a = local.tune(planner, full)
    assert a.progress.submitted == 42 and a.progress.failed == 1
    assert a.progress.remaining == 0
    assert len(a.plan.search.rounds) == 2
    assert all(0 < batch.trained <= 16 for batch in a.plan.search.rounds[1])
    copy = local.tune(planner, part, stop_after=7)
    assert copy.progress.submitted == 7
    b = local.tune(planner, resumed, previous=copy, history=part)
    assert a.plan == b.plan
    assert [(t.id, t.status, t.observation) for t in a.ledger.attempts] == [
        (t.id, t.status, t.observation) for t in b.ledger.attempts
    ]
    assert a == b
    assert b.selection.result.estimate.total_us == pytest.approx(15)
    from io import StringIO
    from rich.console import Console
    from tvm.flex.dispatch.tuning import live

    view = live.Snapshot.from_json((resumed / "flex-live.json").read_text())
    assert view.search_view == b.search_view
    assert view.winning_trials == b.winning_trials
    first = view.winning_trials[b.selection.assignments["call0"].record]
    second = view.winning_trials[b.selection.assignments["call3"].record]
    # Every tiled call0 proposal ties at 1 us. Content-based tie breaking can
    # select a later batch. Verify the origin of the actual winning trace.
    assert first.phase == "warmup" and first.rule == "llvm"
    winning_id = b.ledger.attempts[first.slot - 1].candidate
    proposal = next(p for p in b.plan.candidates if p.id == winning_id)
    assert first.task == proposal.task
    origins = [
        index
        for index, wave in enumerate(b.plan.search.rounds, 1)
        for batch in wave
        if batch.task == proposal.task
        and any(d.trace == proposal.trace and not d.rejection for d in batch.draws)
    ]
    assert origins and first.batch == min(origins)
    assert second.phase == "finite" and second.rule == "serial" and second.batch is None
    assert b.ledger.attempts[first.slot - 1].id == b.selection.assignments["call0"].record
    assert len(b.winning_trials) == 2  # Exclude untuned controls and the repeated output.
    assert "Winning trials" in b.render() and "Winning trials" in view.render()
    assert view.render() + "\n" == (resumed / "flex-live.txt").read_text()
    branches = view.search_view.branches
    assert sum(row.submitted for row in branches) == 42
    assert sum(row.failed for row in branches) == 1
    assert sum(row.admitted for row in branches) == b.progress.eligible
    assert sum(row.generated for row in branches) == sum(len(s.outcomes) for s in b.plan.summaries)
    # A short native population may return fewer draws than its requested batch size.
    labels = {batch.task: batch.trained for batch in b.plan.search.rounds[-1]}
    assert all(
        row.trained == labels[row.task] and row.phase == "warmup"
        for row in branches
        if row.strategy == "llvm"
    )
    assert sorted(row.marginal_us for row in branches if row.marginal_us) == pytest.approx([18, 19])
    assert view.search_view.last_trial.marginal_us == 0
    assert view.search_view.last_trial.wall_us == 38
    assert all(
        row.break_even == (3 if row.strategy == "finite" else 2 * row.submitted)
        for row in branches
        if row.marginal_us
    )
    assert sum(row.submitted for row in branches if row.strategy == "llvm") == 36
    for width in (72, 132):
        sink = StringIO()
        Console(width=width, file=sink).print(view.table())
        assert "Gen/Adm/Paid" in sink.getvalue() and "warmup" in sink.getvalue()
        if width >= 100:
            assert f"#{first.slot} warmup" in sink.getvalue()
            assert f"#{second.slot} serial" in sink.getvalue()
    assert "Break-even" in b.render() and "Break-even" in view.render()
    assert b.selection.assignments["call0"].variant == "call0.scalar"
    assert b.selection.assignments["call3"].variant == "call3.i8_multi4"
    picked = b.selection.assignments["call0"].record
    by_id = {p.id: p for p in b.plan.candidates}
    assert by_id[next(t.candidate for t in b.ledger.attempts if t.id == picked)].rule == "llvm"

    # Simulate the atomic checkpoint between submission and builder return.
    # Its slot stays paid and the first new submission starts after it.
    from tvm.flex.dispatch.tuning.adaptive import project

    restored = project(planner, copy)
    inflight = restored.submit(copy.ledger)
    interrupted = restored.report(inflight, database=part, observations=copy.external)
    recovered = local.tune(
        planner, tmp_path / "recovered", previous=interrupted, history=part, stop_after=2
    )
    assert recovered.progress.submitted == 10 and recovered.progress.remaining == 32
    charged = recovered.ledger.attempts[7]
    assert charged.id == inflight.active.id and charged.reasons == ("interrupted",)
    assert recovered.ledger.attempts[8:] == b.ledger.attempts[8:10]
    assert recovered.progress.wall_us is None
    with pytest.raises(ValueError, match="protocol"):
        local.tune(
            planner,
            tmp_path / "foreign-timer",
            previous=copy,
            history=part,
            options=host.Options(number=253),
        )

    def forbid(*args, **kwargs):
        raise AssertionError("compilation must not ask a cost model")

    monkeypatch.setattr(ms.cost_model, "XGBModel", forbid)
    assert local.tune(planner, tmp_path / "closed", previous=b, history=resumed) == b
    assert (
        local.tune(planner, tmp_path / "no-extra", previous=copy, history=part, stop_after=0)
        == copy
    )
    base = extract(chain(), target=PACKED)
    factory = tuning.replay(base, tuning.Report.from_json(b.to_json()), database=resumed)
    runtime = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    data = np.random.default_rng(42).integers(-128, 128, (32, 32), dtype=np.int8)
    runtime.run(x=data)
    weights = np.arange(1024, dtype="int8").reshape(32, 32)
    y = data.astype("int32") @ weights.astype("int32").T
    z = y.astype("int8").T.astype("int32") @ (weights + 1).astype("int32").T
    for i, expected in enumerate((y, z, y)):
        np.testing.assert_array_equal(runtime.get_output(i).numpy(), expected)


@pytest.mark.parametrize("budget, stop", [(0, None), (6, 0)])
def test_no_paid_slots_still_reports_controls(tmp_path, monkeypatch, budget, stop):
    from tvm.flex.dispatch.tuning import host, local, live

    def forbidden(*args, **kwargs):
        raise AssertionError("an empty run started a new population")

    class Controls:
        def __init__(self, ex, directory, options):
            pass

        def build(self, task, mod):
            return "timing-fixture"

        def measure(self, task, path):
            return [10e-6]

        def close(self):
            pass

    monkeypatch.setattr(host, "Worker", Controls)
    monkeypatch.setattr(ms.cost_model, "XGBModel", forbidden)
    path = tmp_path / "empty"
    report = local.tune(mixed(budget=budget), path, stop_after=stop)
    assert not report.plan.search.rounds
    assert report.progress.remaining == budget
    assert report.selection.result.estimate.total_us == pytest.approx(40)
    assert live.Snapshot.from_json((path / "flex-live.json").read_text()) == live.capture(report)
