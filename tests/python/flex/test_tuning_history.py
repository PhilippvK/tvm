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

"""Completed evidence must match the admitted candidate, including on restart."""

from dataclasses import replace
import pytest
from tvm import meta_schedule as ms
from tvm.flex.dispatch import compiler as fc, tuning

from compiler_fixtures import get_task, one_dense
from planning_fixtures import SCALAR, create, option_target, submit_fake
from space_fixtures import choose, observation


def test_rejects_mismatched_valid_candidate_on_the_same_task():
    spec = create(target=SCALAR, budget=2)
    db = ms.database.MemoryDatabase()
    ledger = spec.built(spec.submit(spec.start()), compile_us=2)
    alternate = spec.candidates[spec.plan.initial[1].id]
    wrong = observation(db, spec.spaces, alternate, 1)
    wrong = replace(wrong, trial=replace(wrong.trial, id=ledger.active.id))
    rejected = spec.complete(ledger, wrong, database=db, run_us=4, wall_us=9)
    assert rejected.attempts[0].reasons == ("candidate",)
    accepted = submit_fake(spec, rejected, db, cost=5)
    assert spec.report(accepted, database=db).selection.result.estimate.total_us == pytest.approx(5)
    with pytest.raises(ValueError, match="evidence|history"):
        spec.report(accepted, database=ms.database.MemoryDatabase())


def test_compatible_looking_wrong_branch_and_incorrect_success_do_not_win(tmp_path):
    spec = create(target=option_target(tmp_path / "local"))
    db = ms.database.MemoryDatabase()
    ex = spec.extraction
    a = get_task(ex, "call0.i8_multi4")
    b = get_task(ex, "call0.unrolled")
    ctx = spec.spaces.for_task(b.id)
    cand = choose(ctx, b.id)
    wrong = observation(db, spec.spaces, cand, 1, task=a.id)
    valid = observation(db, spec.spaces, cand, 6)
    ledger = submit_fake(spec, spec.start(), db, cost=0.25, correct=False)
    report = spec.report(ledger, database=db, observations=[wrong, valid])
    assert report.selection.errors[wrong.id] == ("generator_branch",)
    assert report.progress.failed == 1 and report.progress.completed == 0
    assert report.selection.assignments["call0"].record == valid.id
    assert report.selection.result.estimate.total_us == pytest.approx(6)
    assert "correctness" in report.render() and "generator_branch" in report.render()


def test_strict_resume_and_replay_work_from_json_without_generating_candidates(
    tmp_path, monkeypatch
):
    from tvm.flex.dispatch import space
    from compiler_fixtures import extract

    spec = create(target=SCALAR, budget=2)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    first = submit_fake(spec, spec.start(), db)
    partial = spec.report(spec.submit(first), database=db)
    report = tuning.Report.from_json(partial.to_json())
    restarted = create(target=SCALAR, budget=2)
    assert restarted.resume(report, database=tmp_path) == partial.ledger
    with pytest.raises(ValueError, match="stale"):
        create(target=SCALAR, budget=3).resume(report, database=tmp_path)
    corrupt = replace(report, progress=replace(report.progress, submitted=0))
    with pytest.raises(ValueError, match="accounting"):
        spec.resume(corrupt, database=tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("compile-only replay generated a search space")

    monkeypatch.setattr(space, "create", unexpected)
    files = {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    base = extract(one_dense(), target=SCALAR)
    factory = tuning.replay(base, report, database=tmp_path)
    expected = factory.flex_manifest
    assert (
        tuning.replay(base, report, database=tmp_path, expected_manifest=expected).flex_manifest
        == expected
    )
    wrong = replace(expected, invocations=[replace(expected.invocations[0], symbol="foreign")])
    with pytest.raises(ValueError, match="executor manifest"):
        tuning.replay(base, report, database=tmp_path, expected_manifest=wrong)
    with pytest.raises(ValueError, match="accounting"):
        tuning.replay(base, corrupt, database=tmp_path)
    assert files == {p: p.read_bytes() for p in tmp_path.glob("*.json")}


def test_incomplete_report_is_not_a_replay_plan():
    from compiler_fixtures import extract

    spec = create(budget=0)
    with pytest.raises(ValueError, match="incomplete"):
        tuning.replay(extract(one_dense()), spec.report())


def test_resume_allows_only_forward_progress_on_the_active_attempt():
    spec = create(target=SCALAR, budget=2)
    db = ms.database.MemoryDatabase()
    first = spec.submit(spec.start())
    working = spec.built(first, compile_us=5)
    checkpoint = spec.report(working)
    observed = spec.observe(
        working, db, run_secs=[0.0001], correct=True, launch_ok=True, timestamp=1.0
    )
    done = spec.complete(working, observed, database=db, run_us=6)
    next_one = spec.submit(done)
    assert spec.resume(spec.report(first), updated=working) == working
    assert spec.resume(checkpoint, database=db, updated=next_one) == next_one
    for stale in (spec.start(), first, spec.built(first, compile_us=7)):
        with pytest.raises(ValueError, match="replace|drop"):
            spec.resume(checkpoint, updated=stale)
    with pytest.raises(ValueError, match="replace|drop"):
        spec.resume(spec.report(done, database=db), database=db, updated=working)
    with pytest.raises(ValueError, match="history|database|evidence"):
        spec.resume(checkpoint, updated=done)
