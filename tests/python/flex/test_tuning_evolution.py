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


@pytest.mark.parametrize("target", [PACKED.replace("=1 ", "=4 "), PACKED.replace("llvm", "c")])
def test_unmeasurable_target_cannot_silently_change_worker_or_backend(target):
    with pytest.raises(ValueError, match="LLVM|core|worker|serial target"):
        tuning.create(
            extract(one_dense(), target=target),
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
