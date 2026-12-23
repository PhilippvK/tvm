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

"""Compatibility and measurement validity independently of operator ranking."""

from dataclasses import replace
import math

import pytest
from tvm.flex import dispatch as d

from dispatch_fixtures import dense_case, find


def test_replay_and_measurement_failures_are_distinct():
    _, study, trials = dense_case()
    t = trials[0]
    cases = [
        ({"trace": ()}, "empty_trace"),
        ({"trace": ("EnterPostproc", "Split")}, "trace_order"),
        ({"replayed": False}, "replay"),
        ({"correct": False}, "correctness"),
        ({"launch_ok": False}, "launch"),
        ({"samples": ()}, "missing_samples"),
        ({"samples": (0, -5, None)}, "failed_samples"),
        ({"samples": (1e10,), "unit": "s"}, "failed_samples"),
        ({"samples": (1e10, 0.000001), "unit": "s"}, "failed_samples"),
        ({"task_digest": "old-code"}, "task_digest"),
        ({"task": "orphan"}, "unknown_task"),
    ]
    failed = tuple(replace(t, id=f"bad{i}", **changes) for i, (changes, _) in enumerate(cases))
    rows = d.review(study, (t, *failed))
    assert find(rows, t.id).mean_us == 7
    for bad, (_, reason) in zip(failed, cases):
        row = find(rows, bad.id)
        assert reason in row.reasons and row.mean_us is None
        assert row.trial == bad
    assert find(rows, "bad6").failures == 3
    assert find(rows, "bad8").failures == 1
    with pytest.raises(ValueError, match="duplicate"):
        d.review(study, (t, t))


@pytest.mark.parametrize("unit,factor", [("s", 1e-6), ("ms", 0.001), ("us", 1), ("ns", 1000)])
def test_positive_complete_repeats_and_units(unit, factor):
    _, study, trials = dense_case()
    t = replace(
        trials[0],
        unit=unit,
        samples=(factor, 2 * factor, 6 * factor),
        trace=("Split", "EnterPostproc"),
    )
    (row,) = d.review(study, [t])
    assert row.mean_us == pytest.approx(3) and row.failures == 0 and row.reasons == ()
    assert row.trial.samples == t.samples and row.trial.unit == unit


def test_time_and_provenance_fields():
    _, study, trials = dense_case()
    t = trials[0]
    for changes, match in (
        (dict(unit="cycles"), "unit"),
        (dict(compile_us=-1), "effort"),
        (dict(context=""), "context"),
        (dict(trace=None), "trace"),
        (dict(samples=(True,)), "float"),
        (dict(samples=(math.nan,)), "finite"),
        (dict(samples=(math.inf,)), "finite"),
    ):
        with pytest.raises(ValueError, match=match):
            replace(t, **changes)
    for name in ("source", "target", "catalog", "compiler", "toolchain", "protocol", "resources"):
        value = (
            replace(t.snapshot.resources, provider="another") if name == "resources" else "other"
        )
        foreign = replace(t, snapshot=replace(t.snapshot, **{name: value}))
        (row,) = d.review(study, (foreign,))
        assert name in row.reasons and row.mean_us is None


def test_features_are_never_timings():
    _, study, trials = dense_case()
    t = trials[0]
    features = d.Features(
        schema="v1",
        context=t.context,
        catalog=t.snapshot.catalog,
        implementation=t.task_digest,
        extractor="postproc-v2",
        matrix="tensor-features-digest",
        score=1e-12,
    )
    for change, issue in (
        ({}, None),
        ({"matrix": None}, "missing_matrix"),
        ({"implementation": "stale"}, "implementation"),
        ({"catalog": "edited"}, "catalog"),
        ({"context": "other"}, "context"),
    ):
        (row,) = d.review(study, [replace(t, features=replace(features, **change))])
        assert row.mean_us == 7 and not row.reasons
        assert row.feature_reasons == (() if issue is None else (issue,))
    (row,) = d.review(study, [replace(t, features=features, samples=())])
    assert row.mean_us is None
    assert d.Trial.from_json(row.trial.to_json()).features == features
    with pytest.raises(ValueError, match="schema"):
        replace(features, schema="")


def test_complete_repeats_must_stay_finite_and_positive_in_microseconds():
    _, study, trials = dense_case()
    for unit, sample in (("s", 1e308), ("ns", 5e-324)):
        (row,) = d.review(study, [replace(trials[0], unit=unit, samples=(sample,))])
        assert row.mean_us is None and row.failures == 1
        assert "failed_samples" in row.reasons


def test_catalog_edit_after_extraction_invalidates_prior_records(tmp_path):
    from dispatch_fixtures import CPU, assessment, snapshot

    a, study, trials = dense_case()
    profile = a.resolution.profile
    entry = profile.catalog.get("i8_multi4")
    edited = replace(entry, priority=entry.priority + 1)
    catalog = replace(
        profile.catalog,
        entries=tuple(edited if k.id == entry.id else k for k in profile.catalog.entries),
    )
    path = tmp_path / "edited.json"
    path.write_text(replace(profile, catalog=catalog).to_json())
    other = assessment(target=CPU.replace("host_scalar", str(path)))
    assert other.report == a.report
    assert other.resolution.profile.catalog.digest != study.snapshot.catalog
    with pytest.raises(ValueError, match="stale"):
        d.select(other, study, trials)
    current = replace(study, snapshot=snapshot(other))
    result = d.select(other, current, trials)
    assert result.estimate.total_us is None
    assert all("catalog" in r.reasons and "target" in r.reasons for r in result.trials)
    assert "kernel_digest" in find(result.regions[0].candidates, "A.packed").reasons
    assert d.select(a, study, trials).estimate.total_us == 13
