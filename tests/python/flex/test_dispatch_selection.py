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

"""Hand-computed multi-dispatch examples and independent reference checks."""

from dataclasses import replace
from itertools import product
import random

import pytest
from tvm import meta_schedule as ms
from tvm.flex import dispatch as d

from dispatch_fixtures import (
    assessment,
    candidate,
    changed,
    dense_case,
    dense_graph,
    find,
    region,
    snapshot,
    task,
    trial,
)


def test_thirteen_and_controls():
    a, study, trials = dense_case()
    original = a.to_json(), study.to_json(), tuple(t.to_json() for t in trials)
    with pytest.raises(ValueError, match="duplicate"):
        d.select(a, study, trials + (trials[0],))
    with ms.database.MemoryDatabase() as db:
        result = d.select(a, study, trials)
        assert ms.database.Database.current().same_as(db) and len(db) == 0
    assert (a.to_json(), study.to_json(), tuple(t.to_json() for t in trials)) == original
    assert result.estimate.total_us == result.estimate.known_us == 13
    assert result.estimate.unresolved == ()
    assert {k: v.total_us for k, v in result.controls.items()} == {"default": 21, "trivial": 27}
    assert [r.winner for r in result.regions] == ["A.packed", "B.packed", "C.default"]
    assert [r.cost_us for r in result.regions] == [3, 3, 7]
    assert [result.tasks_for(c.id)[0].id for c in a.report.occurrences] == [
        "packed",
        "packed",
        "default.dynamic",
    ]
    assert result.tasks_for("call0")[0].kernel.id == "i8_multi4"
    assert result.tasks_for("call2")[0].kernel is None
    assert "packing" in str(find(result.regions[2].candidates, "C.packed").reasons)
    assert (
        result.counts.occurrences,
        result.counts.regions,
        result.counts.tasks,
        result.counts.variants,
        result.counts.contexts,
        result.counts.trials,
    ) == (3, 3, 5, 9, 5, 5)
    assert result.counts.eligible == result.counts.measured == 8
    assert d.Result.from_json(result.to_json()) == result
    text = d.format_summary(result)
    for label in (
        "13",
        "default",
        "21",
        "trivial",
        "27",
        "C.packed",
        "packing",
        "mean",
        "us",
        "trials",
        "failures",
        "priority",
        "samples",
    ):
        assert label in text
    assert text.count("winner=") == 3
    for control, total in (("default", 13), ("trivial", 15)):
        single = d.select(a, study, trials, baseline=control)
        assert single.estimate.total_us == total
        assert list(single.controls) == [control]
    with pytest.raises(ValueError, match="baseline"):
        d.select(a, study, trials, baseline="fastest")


def test_determinism_including_missing_trials_and_ties():
    a, study, trials = dense_case()
    rng = random.Random(31)
    expected = d.select(a, study, trials)
    for _ in range(16):

        def shuffle(items):
            return rng.sample(items, len(items))

        amended = replace(
            study,
            regions=shuffle(study.regions),
            tasks=shuffle(study.tasks),
            variants=shuffle(study.variants),
        )
        got = d.select(a, amended, shuffle(trials))
        assert got.to_json() == expected.to_json()
        assert d.format_summary(got) == d.format_summary(expected)
    worse = changed(trials, "trial.trivial", samples=(900, 900))
    assert d.select(a, study, worse).estimate.total_us == 13
    tied = changed(trials, "trial.default", samples=(3, 3))
    high = d.select(a, study, tied)
    assert high.regions[0].winner == "A.packed"
    assert "priority" in high.regions[0].reason
    by_id = replace(study, variants=changed(study.variants, "A.packed", priority=0))
    first = d.select(a, by_id, tied)
    assert first.regions[0].winner == "A.default"
    assert "id" in first.regions[0].reason
    missing = tuple(t for t in trials if "dynamic" not in t.task)
    partial = d.select(a, study, missing)
    assert partial.estimate.total_us is None and partial.estimate.known_us == 6
    assert partial.estimate.unresolved == ("C",)
    assert partial.regions[-1].winner is None and partial.regions[-1].fallback == "C.default"
    assert not partial.tasks_for("call2")
    assert partial.tasks_for("call2", allow_fallback=True)[0].id == "default.dynamic"
    assert "unmeasured" in d.format_summary(partial)
    assert "incomplete" in d.format_summary(partial)
    # A missing losing alternative reduces coverage only.
    observed = d.select(a, study, tuple(t for t in trials if t.task != "trivial"))
    assert observed.estimate.total_us == 13 and observed.counts.measured == 6
    assert observed.controls["trivial"].total_us is None


def test_occurrence_eligibility_wins_over_shared_task_and_search_effort():
    a, study, trials = dense_case()
    restricted = replace(
        study, variants=changed(study.variants, "B.packed", blocked=("alignment",))
    )
    result = d.select(a, restricted, trials)
    assert result.estimate.total_us == 17
    assert "alignment" in find(result.regions[1].candidates, "B.packed").reasons
    twice = replace(study, regions=changed(study.regions, "A", executions=2))
    expensive = changed(trials, "trial.packed", compile_us=200, tuning_us=300)
    result = d.select(a, twice, expensive)
    assert result.estimate.total_us == 16
    assert result.counts.trials == 5 and result.compile_us == 200 and result.tuning_us == 300
    assert result.controls["default"].total_us == 28
    assert result.counts.executions == 4


def test_all_handover_calls_including_a_view():
    a = assessment(dense_graph(handover=True))
    rs, ts, vs = [], [], []
    for c in a.report.occurrences:
        r = region(a, c.id, c.id)
        base = task(a, c.id, c.id, compute=c.operator)
        rs.append(r)
        ts.append(base)
        vs.append(candidate(r, base, control="default"))
        if c.operator != "nn.dense":
            continue
        dot = task(a, "dot." + c.id, c.id, kernel_id="i8_dot4")
        ts.append(dot)
        vs.append(candidate(r, dot))
    study = d.Study(snapshot(a), rs, ts, vs)
    result = d.select(a, study, [trial(study, t, 1 if t.kernel else 4) for t in ts])
    assert [r.cost_us for r in result.regions] == [1, 1, 4, 4]
    assert result.estimate.total_us == 10
    assert "shape" in str(result.regions[-1].candidates)


def test_fused_vs_split_and_multiplicity():
    a = assessment()
    r = region(a, "whole", "call0", "call1", "call2", executions=2)
    fused = task(a, "fused", *r.calls, compute="batch")
    one = task(a, "a", "call0")
    two = task(a, "bc", "call1", "call2")
    v = candidate(r, fused)
    split = d.Variant(
        "split",
        r.id,
        r.interface,
        (d.Step("a", ("call0",), count=2), d.Step("bc", ("call1", "call2"))),
        charges=(d.Charge("boundary", "copy", 1),),
        packing_us=20,
        storage_bytes=32,
    )
    study = d.Study(snapshot(a), (r,), (fused, one, two), (v, split))
    trials = [trial(study, t, x) for t, x in zip((fused, one, two), (9, 2, 3))]
    result = d.select(a, study, trials)
    assert result.estimate.total_us == 16
    assert result.packing_us == 20 and result.storage_bytes == 32
    assert result.tasks_for("call1") == result.tasks_for("call2") == (two,)
    assert result.regions[0].winner == "split"
    assert d.select(a, study, trials[:2]).estimate.total_us == 18
    assert d.select(a, study, trials[1:2]).estimate.total_us is None


def test_exhaustive_reference():
    # The oracle knows the legal set, not the selector's costs or reduction order.
    a, study, trials = dense_case()
    rng = random.Random(222)
    for _ in range(50):
        costs = {t.id: rng.randint(1, 20) for t in study.tasks}
        rows = [replace(t, samples=(costs[t.task],)) for t in trials]
        blocked = rng.choice([True, False])
        model = replace(
            study,
            variants=changed(study.variants, "B.packed", blocked=("blocked",) if blocked else ()),
        )
        legal = [
            ("packed", "default", "trivial"),
            ("default", "trivial") if blocked else ("packed", "default", "trivial"),
            ("default.dynamic", "trivial.dynamic"),
        ]
        brute = min(sum(costs[name] for name in combination) for combination in product(*legal))
        assert d.select(a, model, rows).estimate.total_us == brute


def test_numerical_contract_and_content_rejections():
    a, study, trials = dense_case()
    original = find(study.variants, "A.packed")
    for changes, cause in (
        (
            {"interface": replace(original.interface, numerical="unequal-scale-rounding")},
            "numerical",
        ),
        ({"interface": study.regions[1].interface}, "interface"),
    ):
        wrong = replace(study, variants=changed(study.variants, original.id, **changes))
        row = d.select(a, wrong, trials).regions[0]
        assert row.winner == "A.default"
        assert cause in str(find(row.candidates, original.id).reasons)
    packed = find(study.tasks, "packed")
    for t, reason in (
        (replace(packed, kernel=replace(packed.kernel, digest="old")), "kernel_digest"),
        (replace(packed, numerical="unsafe"), "numerical"),
        (replace(packed, bindings=task(a, "b", "call1").bindings, reuse_proof=None), "binding"),
    ):
        model = replace(study, tasks=tuple(t if x.id == t.id else x for x in study.tasks))
        obs = changed(trials, "trial.packed", task_digest=t.digest)
        row = d.select(a, model, obs).regions[0]
        assert reason in str(find(row.candidates, original.id).reasons)
        assert row.winner == "A.default"


def test_repeated_trials_and_failures():
    a, study, trials = dense_case()
    prior = find(trials, "trial.packed")
    better = replace(prior, id="best", samples=(1, 3), trace=("Split(4)",))
    failure = replace(prior, id="partial", samples=(1e-8, 1e10), unit="s")
    foreign = replace(
        prior, id="foreign", samples=(0.01,), snapshot=replace(prior.snapshot, target="another")
    )
    result = d.select(a, study, (*trials, better, failure, foreign))
    assert result.estimate.total_us == 11
    assert result.counts.trials == 8 and result.counts.contexts == 5
    row = find(result.regions[0].candidates, "A.packed")
    assert row.steps[0].record == "best"
    assert row.steps[0].trials == 4 and row.steps[0].failures == 1
    assert find(result.trials, "foreign").reasons == ("target",)
    assert "partial" in d.format_summary(result) and "target" in d.format_summary(result)
    no_good = [t for t in trials if t.task != "packed"] + [failure, foreign]
    result = d.select(a, study, no_good)
    assert result.estimate.total_us == 21
    assert "failed_samples" in str(find(result.regions[0].candidates, "A.packed").reasons)
    with pytest.raises(ValueError, match="duplicate"):
        d.select(a, study, trials + trials)


def test_explicit_control_equivalence():
    a = assessment()
    r = region(a, "group", "call0", "call1", "call2")
    t = task(a, "same", *r.calls)
    default = candidate(r, t, "base", control="default")
    trivial = candidate(r, t, "plain", control="trivial")
    with pytest.raises(ValueError, match="equivalence"):
        d.Study(snapshot(a), (r,), (t,), (default, trivial))
    variants = [replace(v, equivalence="verified identical binary") for v in (default, trivial)]
    st = d.Study(snapshot(a), (r,), (t,), variants)
    result = d.select(a, st, [trial(st, t, 10)])
    assert result.counts.trials == 1
    assert result.controls["default"].total_us == result.controls["trivial"].total_us == 10
    assert result.estimate.total_us == 10


def test_equivalence_cannot_hide_a_duplicate_search_variant():
    a, study, _ = dense_case()
    v = replace(find(study.variants, "A.default"), equivalence="same binary")
    extra = (
        v,
        replace(v, id="A.search", control=None),
        replace(v, id="A.search.alias", control=None),
    )
    with pytest.raises(ValueError, match="duplicate alternative"):
        replace(study, variants=extra + tuple(v for v in study.variants if v.region != "A"))


@pytest.mark.parametrize("same_weight", [False, True])
def test_assignment_preserves_content_separately_from_timing_reuse(same_weight):
    a, study, trials = dense_case(same_weight=same_weight)
    result = d.select(a, study, trials)
    assert d.Result.from_json(result.to_json()).assignments == result.assignments
    left, right, dynamic = [result.assignments[c.id] for c in a.report.occurrences]
    assert left.region == "A" and right.region == "B"
    assert left.variant == "A.packed" and right.variant == "B.packed"
    assert left.workload == right.workload == dynamic.workload
    assert left.task == right.task == "packed"
    assert left.record == right.record == "trial.packed"
    assert left.constant_id == a.report.occurrences[0].weight.constant_id
    assert (left.constant_id == right.constant_id) == same_weight
    assert left.packing_key and right.packing_key
    assert (left.packing_key == right.packing_key) == same_weight
    assert dynamic.constant_id is dynamic.packing_key is None
    changed_pack = replace(study, tasks=changed(study.tasks, "packed", packing="blocked-N4-v2"))
    other = d.select(a, changed_pack, [trial(changed_pack, find(changed_pack.tasks, "packed"), 3)])
    assert other.assignments["call0"].packing_key != left.packing_key
    missing = other.assignments["call2"]
    assert missing.task is missing.variant is missing.record is None
    assert other.tasks_for("call2", allow_fallback=True)[0].id == "default.dynamic"


def test_trivial_control_cannot_take_a_search_trace():
    a, study, trials = dense_case()
    t = find(trials, "trial.trivial")
    fast = replace(t, id="tiled", trace=("Split(4)", "EnterPostproc"), samples=(0.1,))
    result = d.select(a, study, trials + (fast,))
    assert result.controls["trivial"].total_us == 27 and result.estimate.total_us == 13
    assert find(result.regions[0].candidates, "A.trivial").steps[0].nontrivial_traces == ("tiled",)
    assert "excluded nontrivial_trace=tiled" in d.format_summary(result)
    partial = d.select(a, study, [fast])
    assert partial.estimate.total_us is None
    assert "nontrivial_trace" in find(partial.regions[0].candidates, "A.trivial").reasons


def test_ambient_database_with_history_is_neither_queried_nor_written(monkeypatch):
    import tvm
    from tvm import te

    a, study, trials = dense_case()
    x = te.placeholder((4,), name="x")
    y = te.compute((4,), lambda i: x[i] + 1, name="y")
    mod = tvm.IRModule({"main": te.create_prim_func([x, y])})
    sch = tvm.tir.Schedule(mod)
    sch.enter_postproc()
    with ms.database.MemoryDatabase() as db:
        work = db.commit_workload(mod)
        record = ms.database.TuningRecord(
            sch.trace,
            work,
            [1e-10],
            tvm.target.Target("llvm"),
            ms.arg_info.ArgInfo.from_prim_func(mod["main"]),
        )
        db.commit_tuning_record(record)
        original = record.as_json()

        def unexpected(*args, **kwargs):
            pytest.fail("Offline selection accessed native database")

        with monkeypatch.context() as patch:
            for name in (
                "get_top_k",
                "get_all_tuning_records",
                "commit_workload",
                "commit_tuning_record",
                "query_tuning_record",
            ):
                patch.setattr(ms.database.Database, name, unexpected)
            assert d.select(a, study, trials).estimate.total_us == 13
        assert ms.database.Database.current().same_as(db) and len(db) == 1
        assert db.get_all_tuning_records()[0].as_json() == original
