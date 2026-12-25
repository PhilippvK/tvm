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

"""Check live accounting against the offline oracle and the 8O call boundaries."""

from dataclasses import replace
from io import StringIO
import json

import pytest
from rich.console import Console
from tvm import meta_schedule as ms
from tvm.flex import dispatch as d
from tvm.flex.dispatch.tuning import live

from dispatch_fixtures import (
    assessment,
    changed,
    dense_case,
    dense_graph,
    layout_case,
    region,
    snapshot,
    task,
    trial,
)
from planning_fixtures import SCALAR, create, submit_fake


def stats(index=0, **kwargs):
    # This unverified minimum is deliberately faster than all feasible routes.
    return dict(
        dict(
            id=index,
            name="union",
            trials=4,
            build_errors=1,
            run_errors=1,
            weight=99,
            best_latency_ms=0.0001,
            flop=2560,
            done=False,
        ),
        **kwargs,
    )


def test_once_per_occurrence_separate_effort_and_shared_context():
    a, study, trials = dense_case()
    study = replace(study, regions=changed(study.regions, "A", executions=2))
    expensive = changed(trials, "trial.packed", compile_us=200, tuning_us=300)
    result = d.select(a, study, expensive)
    binding = live.Binding("union", ("default", "packed"))
    view = live.capture(result, (binding,), [stats()])
    assert view.result == result and view.result.estimate.total_us == 16
    assert view.result.controls["default"].total_us == 28
    assert view.result.controls["trivial"].total_us == 36
    (row,) = view.scheduler
    assert row.tasks == ("default", "packed") and row.calls == ("call0", "call1", "call2")
    assert row.trials == 4 and row.best_us == pytest.approx(0.1)
    assert row.weight == 99 and row.build_errors == row.run_errors == 1
    assert view.result.counts.trials == 5
    assert live.Snapshot.from_json(view.to_json()) == view
    assert d.format_summary(result) in view.render()
    assert "compilation=200" in view.render() and "tuning=300" in view.render()
    assert "trial.packed" in view.render()
    for width in (63, 135):
        out = StringIO()
        Console(width=width, file=out).print(view.table())
        text = out.getvalue()
        for value in ("16 us", "28 us", "36 us", "A.packed", "C.default", "union", "4", "99"):
            assert value in text


def test_partial_stale_controls_and_impossible_layout_minima():
    a, study, trials = dense_case()
    trials = tuple(t for t in trials if "dynamic" not in t.task)
    stale = changed(trials, "trial.packed", task_digest="0" * 64)
    partial = live.capture(d.select(a, study, stale))
    assert partial.result.estimate.total_us is None
    assert partial.result.estimate.known_us == 14
    assert partial.result.estimate.unresolved == ("C",)
    assert "incomplete" in partial.render() and "Rejected trial trial.packed" in partial.render()
    assert "fallback=C.default" in partial.render()
    a, study, trials = layout_case(price=2)
    result = d.select(a, study, trials)
    assert result.estimate.total_us == 9  # AX + BX, cheaper than either switch-complete route
    assert result.regions[0].winner == "XX"
    assert "conversion" in live.capture(result).render()
    missing = replace(study, shared=(d.Charge("transition", "switch", None),))
    view = live.capture(d.select(a, missing, trials))
    assert view.result.estimate.total_us is None
    assert "edge:transition" in view.render()


def test_three_sources_one_launch_and_successor_switch():
    # Replay the 8O warm/fused call8..11 span decompositions on a four-call fixture.
    # Stand-in ops only. Each span is work + bind, both in microseconds.
    a = assessment(dense_graph(handover=True))
    calls = tuple(c.id for c in a.report.occurrences)
    r = region(a, "site", *calls)
    warm = [task(a, f"w{i}", c) for i, c in enumerate(calls)]
    fused = [task(a, "f8", *calls[:3]), task(a, "f11", calls[3])]
    switch = d.Charge("to-one", "switch", 19.879189)
    merged = d.Variant(
        "fused",
        r.id,
        r.interface,
        (d.Step("f8", calls[:3]), d.Step("f11", calls[3:])),
        charges=(switch,),
    )
    split = d.Variant(
        "warm", r.id, r.interface, tuple(d.Step(t.id, (c,)) for t, c in zip(warm, calls))
    )
    study = d.Study(snapshot(a), (r,), warm + fused, (merged, split))
    spans = (83.048067, 81.455067, 212.662444, 14.662867, 107.484722, 9.405078)
    trials = [trial(study, t, price) for t, price in zip(warm + fused, spans)]

    def total(s, history):
        return live.capture(d.select(a, s, history)).result.estimate.total_us

    assert total(study, trials[:3]) is None
    assert total(study, trials[:-1]) == pytest.approx(sum(spans[:4]))
    assert total(study, trials) == pytest.approx(136.768989)
    unpriced = replace(merged, charges=(replace(switch, us=None),))
    assert total(replace(study, variants=(unpriced, split)), trials) == pytest.approx(
        sum(spans[:4])
    )
    view = live.capture(d.select(a, study, trials), (live.Binding("union", ("f8",)),), [stats()])
    assert view.scheduler[0].calls == calls[:3]
    assert view.result.counts.occurrences == 4
    assert [view.result.assignments[c].task for c in calls] == ["f8", "f8", "f8", "f11"]


def test_binding_validation_and_failed_attempt(tmp_path):
    result = d.select(*dense_case())
    bound = live.Binding("union", ("packed",))
    for bindings, rows in (
        ((bound,), []),
        ((bound,), [stats(1)]),
        ((bound,), [stats(name="stale")]),
        ((live.Binding("union", ("unknown",)),), [stats()]),
        ((bound, bound), [stats(), stats()]),
    ):
        with pytest.raises(ValueError):
            live.capture(result, bindings, rows)
    spec = create(target=SCALAR, budget=2)
    db = ms.database.MemoryDatabase()
    ledger = submit_fake(spec, spec.start(), db, correct=False)
    report = spec.report(ledger, database=db)
    view = live.capture(report)
    assert view.progress.failed == 1 and view.progress.completed == 0
    assert view.progress.submitted == 1 and view.result.estimate.total_us is None
    assert "correctness" in view.render()
    assert view.coverage == report.coverage
    view.save(tmp_path)
    assert json.loads((tmp_path / "flex-live.json").read_text()) == view.to_dict()
    assert (tmp_path / "flex-live.txt").read_text() == view.render() + "\n"
    assert live.Snapshot.from_json(view.to_json()) == view


@pytest.mark.parametrize("tty", [False, True])
def test_refresh_writes_complete_native_and_logical_views(tmp_path, tty):
    from tvm.flex.dispatch.tuning.display import Display

    a, study, trials = dense_case()
    binding = live.Binding("union", ("default", "packed"))
    out = StringIO()
    console = Console(file=out, width=123, height=25, force_terminal=tty, color_system=None)
    evidence = d.select(a, study, ())
    with Display((binding,), lambda: evidence, console=console, directory=tmp_path) as display:
        display.update([stats(trials=0, best_latency_ms=1e9)])
        assert display.snapshot.scheduler[0].best_us is None
        assert "incomplete" in out.getvalue()
        assert "incomplete" in (tmp_path / "flex-live.txt").read_text()
        evidence = d.select(a, study, trials)
        display.update([stats(done=True)])
        assert "13 us" in out.getvalue()
    assert live.Snapshot.from_json((tmp_path / "flex-live.json").read_text()).result == evidence
    assert "A.packed" in out.getvalue()
    assert ("\x1b[" in out.getvalue()) == tty
