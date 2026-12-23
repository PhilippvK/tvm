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

"""Finite allocation and interrupted attempts have exactly one global charge."""

from dataclasses import replace

import pytest
from tvm import meta_schedule as ms
from tvm.flex.dispatch import tuning, space

from compiler_fixtures import PROOF, extract, get_task, one_dense, pair_dense
from planning_fixtures import SCALAR, SMALL, create, option_target, submit_fake, three


def rows(spec):
    choices = {i.task: i for i in spec.extraction.links}
    return [
        (choices[c.task].variant, c.rule, c.order, c.factor, c.unroll) for c in spec.plan.initial
    ]


def test_round_robin_counts_unique_searchable_tasks_and_original_occurrences():
    spec = create(three(), budget=10)
    ex = spec.extraction
    assert len(ex.study.tasks) == 14 and len(ex.search_tasks) == 8
    order = [item.task for item in spec.plan.initial]
    assert set(order[:8]) == set(ex.search_tasks)
    assert order[8:] == order[:2]
    region = {link.task: link.region for link in ex.links}
    assert [region[k] for k in order[:6]] == ["call0", "call1", "call2"] * 2
    assert len(spec.plan.candidates) == 24
    assert {s.id for s in spec.plan.candidates} == set(spec.candidates)
    assert spec.plan == tuning.Plan.from_json(spec.plan.to_json())
    assert spec.plan == create(three(), budget=10).plan
    assert spec.plan.initial[:2] == create(three(), budget=2).plan.initial


def test_partitions_have_the_same_starts_for_one_cap(tmp_path):
    base = extract(one_dense(m=12), target=option_target(tmp_path / "local"))

    def planner(union):
        config = space.Config(max_schedules=7, union=union)
        return tuning.create(base, budget=17, config=config, seed=34)

    separate, union = planner(False), planner(True)
    assert len(union.spaces.contexts) == 2 and len(separate.spaces.contexts) == 3
    assert rows(separate) == rows(union) and len(rows(union)) == 17
    assert len(rows(union)) < len(union.plan.candidates)
    with pytest.raises(ValueError, match="plan"):
        union.validate(separate.start())


def test_shared_task_consumes_one_attempt_for_both_regions():
    spec = create(pair_dense(), target=SCALAR, reuse_proof=PROOF, budget=1)
    assert len(spec.extraction.search_tasks) == 1
    assert len(spec.spaces.contexts[0].links) == 2
    db = ms.database.MemoryDatabase()
    ledger = submit_fake(spec, spec.start(), db)
    assert len(ledger.attempts) == 1 and not spec.pending(ledger)
    with pytest.raises(ValueError, match="budget"):
        spec.submit(ledger)
    report = spec.report(ledger, database=db)
    assert report.selection.result.estimate.total_us == pytest.approx(8)
    assert report.progress.completed == report.progress.submitted == 1
    assert len(report.selection.result.assignments) == 2


def test_interrupted_submission_requires_an_explicit_outcome(tmp_path):
    spec = create(target=SCALAR, budget=4)
    db = ms.database.MemoryDatabase()
    before = spec.start()
    reserved = spec.submit(before)
    assert before.active is None and reserved.active.status == "submitted"
    path = tmp_path / "ledger.json"
    reserved.save(path)
    restored = tuning.Ledger.load(path)
    assert reserved == restored
    spec.validate(restored)
    with pytest.raises(ValueError, match="active"):
        spec.submit(restored)
    with pytest.raises(ValueError, match="built"):
        spec.observe(restored, db, run_secs=[1], correct=True, launch_ok=True)
    aborted = spec.fail(restored, "interrupted", compile_us=3, wall_us=4)
    first = aborted.attempts[0]
    assert first.reasons == ("interrupted",)
    retried = submit_fake(spec, aborted, db, repeat=first.id)
    assert retried.attempts[1].number == 2
    assert retried.attempts[1].candidate == first.candidate
    assert retried.attempts[1].id != first.id
    with pytest.raises(ValueError, match="latest"):
        spec.submit(retried, repeat=first.id)
    repeated = submit_fake(spec, retried, db, repeat=retried.attempts[1].id)
    assert len(spec.pending(repeated)) == 1
    done = submit_fake(spec, repeated, db, correct=False)
    report = spec.report(done, database=db)
    p = report.progress
    assert (p.budget, p.planned, p.submitted, p.built, p.failed, p.completed) == (4, 4, 4, 3, 2, 2)
    assert (p.retried, p.repeated, p.remaining) == (1, 1, 0)
    assert (p.compile_us, p.run_us, p.wall_us) == (9, 9, 22)
    assert "correctness" in done.attempts[-1].reasons
    assert report.selection.result.estimate.total_us == pytest.approx(4)
    assert len({a.id for a in done.attempts}) == 4
    done.save(path)
    again = create(target=SCALAR, budget=4)
    assert again.report(tuning.Ledger.load(path), database=db) == report
    with pytest.raises(ValueError, match="budget"):
        spec.submit(done, repeat=done.attempts[-1].id)


def test_failed_build_and_no_valid_tile_are_explicit():
    spec = create(target=SCALAR, budget=8)
    ledger = spec.fail(spec.submit(spec.start()), "build", compile_us=7, wall_us=11)
    assert len(spec.pending(ledger)) == 2
    assert spec.report(ledger).progress.failed == 1
    assert spec.report(ledger).progress.built == 0
    assert spec.report(ledger).selection.result.estimate.total_us is None
    blocked = create(
        target=SCALAR, budget=8, config=space.Config(rules=("tiled",), row_tiles=(5,), unroll=())
    )
    assert not blocked.plan.initial
    assert blocked.report().progress.rejected == 1
    assert "exact row" in blocked.report().render()
    assert blocked.report().progress.submitted == 0
    assert blocked.report().selection.result.estimate.total_us is None
    with pytest.raises(ValueError, match="exhausted"):
        blocked.submit(blocked.start())


@pytest.mark.parametrize("bad", [-1, True, 0.5])
def test_bad_cap_fails_before_generation(bad, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid options should fail before generation")

    monkeypatch.setattr(space, "create", unexpected)
    with pytest.raises(ValueError, match="budget"):
        create(budget=bad)


def test_corrupt_or_unrelated_ledger_fails_closed():
    spec = create(target=SCALAR, budget=3)
    progress = spec.submit(spec.start())
    with pytest.raises(ValueError, match="attempt"):
        spec.validate(replace(progress, attempts=[replace(progress.active, id="unknown")]))
    with pytest.raises(ValueError, match="candidate"):
        spec.validate(
            replace(
                progress, attempts=[replace(progress.active, candidate=spec.plan.initial[1].id)]
            )
        )
    with pytest.raises(ValueError, match="plan"):
        create(target=SCALAR, seed=4, budget=3).validate(progress)
    with pytest.raises(ValueError):
        spec.built(progress, compile_us=-1)
    empty = create(target=SCALAR, budget=0)
    assert not empty.plan.initial and empty.report().progress.planned == 0


def test_duplicates_are_filtered_before_submission(monkeypatch):
    generate = space.Context.generate

    def add_duplicate(ctx):
        assert not generate(ctx).rejected
        prefixes = ctx.context.generate_design_space()
        return ctx.process([*prefixes, prefixes[0].copy()])

    monkeypatch.setattr(space.Context, "generate", add_duplicate)
    spec = create(target=SCALAR, budget=20)
    p = spec.report().progress
    assert (p.generated, p.duplicates, p.eligible, p.planned, p.submitted) == (3, 1, 3, 3, 0)
    assert p.remaining == 20


def test_resume_built_and_reject_failed_launch(tmp_path):
    spec = create(target=SCALAR, budget=1)
    db = ms.database.MemoryDatabase()
    built = spec.built(spec.submit(spec.start()), compile_us=8)
    path = tmp_path / "ledger.json"
    built.save(path)
    ledger = tuning.Ledger.load(path)
    assert spec.report(ledger).progress.wall_us is None
    with pytest.raises(ValueError, match="active"):
        spec.built(ledger, compile_us=1)
    for repeats in ([], [-1], [float("inf")], [True]):
        with pytest.raises(ValueError, match="run_secs"):
            spec.observe(ledger, db, run_secs=repeats, correct=True, launch_ok=True)
    assert len(db) == 0
    obs = spec.observe(ledger, db, run_secs=[1], correct=True, launch_ok=False)
    finished = spec.complete(ledger, obs, database=db, run_us=0)
    assert finished.attempts[0].reasons == ("launch",)
    report = spec.report(finished, database=db)
    assert report.progress.remaining == report.progress.completed == 0
    assert report.selection.result.estimate.total_us is None
