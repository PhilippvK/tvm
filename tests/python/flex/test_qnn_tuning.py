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

"""Exercise bounded native MS generation and one-count reporting for QNN alternatives."""

import io

import numpy as np
import pytest
from tvm import meta_schedule as ms
from tvm.flex.dispatch import space, tuning
from tvm.flex.dispatch.tuning import live

from compiler_fixtures import fc, get_task
from planning_fixtures import submit_fake
from qnn_fixtures import COVER, dense_chain, execute, matrix


def test_tuning_counts_one_winner_and_reports_covered_calls():
    mod, x, ref = dense_chain()
    base = matrix(mod)
    config = space.Config(rules=("serial", "fused_local"), orders=("mn",))
    planner = tuning.create(base, budget=24, config=config, seed=3)
    ex = planner.extraction
    assert set(p.task for p in planner.plan.initial) == set(ex.search_tasks)
    assert len(planner.plan.initial) == 8
    db = ms.database.MemoryDatabase()
    winner = get_task(ex, "graph.option3")
    ledger = planner.start()
    for p in planner.plan.initial:
        duration = 2 if p.task == winner.id and p.rule == "fused_local" else 5
        ledger = submit_fake(planner, ledger, db, cost=duration)
    report = planner.report(ledger, database=db)
    result = report.selection.result
    assert result.estimate.total_us == 2
    assert report.graph.total_us == 2 and report.graph.peak_bytes == ref.nbytes + 4
    assert {v.record for v in report.graph.calls.values()} == {
        a.record for a in result.assignments.values()
    }
    assert [
        r.cost_us for r in result.regions[0].candidates if r.id == "graph.base"
    ] == pytest.approx([15])
    assert {a.task for a in result.assignments.values()} == {winner.id}
    stats = dict(
        id=0,
        name="local",
        trials=2,
        build_errors=0,
        run_errors=0,
        weight=1,
        best_latency_ms=0.002,
        flop=7640,
        done=True,
    )
    view = live.capture(report, (live.Binding("local", (winner.id,)),), [stats])
    assert view.scheduler[0].calls == COVER
    assert view.scheduler[0].weight == 1
    assert view.result.counts.trials == 8
    assert live.Snapshot.from_json(view.to_json()) == view
    text = view.render()
    assert "call0,call1,call2 workers=1" in text
    assert "qnn=direct" in text and "fused=bias_requantize" in text
    assert "qnn=canonical" in text
    assert ex.tasks[winner.id].weight == 1
    graph = fc.select_graph(ex, report.selection.observations, database=db)
    assert graph.total_us == 2 and graph.calls["call0"].temporary_bytes == 4
    factory = fc.build(ex, graph, database=db)
    np.testing.assert_array_equal(execute(factory, x=x)[0], ref)

    saved = tuning.Report.from_json(report.to_json())
    planner.resume(saved, database=db)
    reloaded = tuning.replay(base, saved, database=db, expected_manifest=factory.flex_manifest)
    np.testing.assert_array_equal(execute(reloaded, x=x)[0], ref)

    rich = pytest.importorskip("rich.console")
    output = io.StringIO()
    rich.Console(file=output, width=180, color_system=None).print(view.table())
    assert "direct" in output.getvalue() and "fused" in output.getvalue()


def test_partial_evidence_reprices_graph_and_replays_cross_column_winner():
    from dataclasses import replace
    from qnn_fixtures import convolution_columns
    from space_fixtures import observation

    base, x, (ref,) = convolution_columns()
    edge = "call2.0:NCHW->NHWC"
    config = space.Config(rules=("serial", "fused_local"), orders=("mn",))
    opts = dict(seed=3, budget=2, config=config)
    planner = tuning.create(base, conversion_us={edge: 2}, **opts)
    ex = planner.extraction
    db = ms.database.MemoryDatabase()
    initial = planner.report()
    assert initial.graph.total_us is None and initial.graph.missing
    records = []
    for task, rule, cost in (
        (get_task(ex, "graph.option2"), "fused_local", 4),
        (get_task(ex, "graph.base", 3), "serial", 3),
    ):
        report = planner.spaces.for_task(task.id).generate()
        candidate = next(c for c in report.candidates if c.rule == rule)
        records.append(observation(db, planner.spaces, candidate, cost))
    blocked = tuning.create(base, **opts).report(database=db, observations=records)
    assert blocked.graph.total_us is None
    with pytest.raises(ValueError, match="incomplete"):
        tuning.replay(base, blocked, database=db)
    report = planner.report(database=db, observations=records)
    assert report.selection.result.estimate.total_us is None
    assert report.graph.total_us == pytest.approx(9) and report.graph.charges == {edge: 2}
    assert "Graph 9 us" in report.render()
    assert "Graph 9 us" in live.capture(report).render()
    assert "Complete extraction columns" in report.render()
    # Add a whole-column competitor with the same physical conversion. It
    # should now have a finite price, without displacing the mixed winner.
    competitor = get_task(ex, "graph.option3")
    candidates = planner.spaces.for_task(competitor.id).generate().candidates
    candidate = next(c for c in candidates if c.rule == "fused_local")
    extra = observation(db, planner.spaces, candidate, 7)
    priced = planner.report(database=db, observations=records + [extra])
    assert priced.selection.result.estimate.total_us == pytest.approx(12)
    assert priced.graph.total_us == pytest.approx(9)
    assert "conversion " + edge + " x1 at 2 us" in priced.render()
    tuning.replay(base, priced, database=db)
    saved = tuning.Report.from_json(report.to_json())
    factory = tuning.replay(base, saved, database=db)
    assert len(factory.flex_manifest.invocations) == 3
    np.testing.assert_array_equal(execute(factory, x=x)[0], ref)
    with pytest.raises(ValueError, match="inconsistent|stale"):
        tuning.replay(base, replace(report, graph=replace(report.graph, total_us=3)), database=db)
    with pytest.raises(ValueError, match="inconsistent|stale|plan"):
        tuning.replay(
            base,
            replace(report, plan=replace(report.plan, prices=blocked.plan.prices)),
            database=db,
        )


def test_host_inputs_use_bound_weights_for_offline_correction():
    from tvm.flex.dispatch.tuning import host as runner
    from qnn_fixtures import dense, host

    mod, _, _ = dense()
    ex = fc.extract(
        mod,
        host(),
        numerical="exact",
        toolchain="llvm",
        protocol="check",
        per_call={"call0": [fc.Implementation(qnn="direct")]},
    )
    expected = mod["main"].body.args[1].data.numpy()
    for name in ("graph.base", "graph.option1"):
        task = get_task(ex, name)
        arrays = runner._arguments(ex, task.id)
        np.testing.assert_array_equal(arrays[1], expected)
        if name == "graph.option1":
            np.testing.assert_array_equal(arrays[-2], 5 * expected.sum(axis=1, dtype="int64"))
    assert runner.protocol(ex, runner.Options())["input_generation"] == "source-constants-v1"

    source, _, _ = dense_chain()
    ex = matrix(source)
    args = runner._arguments(ex, get_task(ex, "graph.base", 1).id)
    np.testing.assert_array_equal(args[1], source["main"].body.args[0].args[1].data.numpy())


def test_constant_inputs_follow_physical_axes_and_dynamic_weights():
    import tvm
    from tvm import relay
    from tvm.flex import dispatch as d
    from compiler_fixtures import extract
    from qnn_fixtures import host, convolution_columns

    data = np.arange(60, dtype="int8").reshape(1, 3, 4, 5)
    w = relay.var("w", shape=(7, 3, 1, 1), dtype="int8")
    conv = relay.qnn.op.conv2d(
        relay.const(data),
        w,
        relay.const(4),
        relay.const(-2),
        relay.const(0.25),
        relay.const(0.5),
        channels=7,
        kernel_size=(1, 1),
        out_dtype="int32",
    )
    mod = tvm.IRModule.from_expr(conv)
    base = extract(mod, target=host())
    work = next(iter(base.assessment.report.workloads.values()))
    spec = d.conv_layout(work, "NHWC", "OIHW", "NCHW")
    ex = extract(
        mod, target=host(), per_call={"call0": [fc.Implementation(layout=spec, qnn="direct")]}
    )
    link = next(l for l in ex.links if l.variant == "graph.option1")
    x, weight, *_ = ex.constant_inputs(link)
    np.testing.assert_array_equal(x, data.transpose(0, 2, 3, 1))
    assert weight is None

    ex, _, _ = convolution_columns()
    link = next(l for l in ex.links if l.variant == "graph.option2" and l.calls == COVER)
    values = ex.constant_inputs(link)
    assert values[0] is None and values[1].shape == (6, 1, 1, 4)
    assert all(v is not None for v in values[1:])
    with pytest.raises(ValueError, match="foreign"):
        ex.constant_inputs(base.links[0])


def test_switch_costs_use_physical_fused_boundaries_only():
    import tvm
    from tvm import relay
    from tvm.flex import dispatch as d
    from compiler_fixtures import extract, native
    from qnn_fixtures import chain, DOUBLE, FUSE, host

    mod, _, _ = chain(source="NCHW", expose=True)
    quantized = mod["main"].body.fields[1]
    c = relay.const
    conv = relay.qnn.op.conv2d(
        quantized,
        c(np.ones((8, 6, 3, 3), "int8")),
        c(-3),
        c(0),
        c(1.0),
        c(0.25),
        kernel_size=(3, 3),
        channels=8,
        padding=(1, 1),
        out_dtype="int32",
    )
    choices = {
        "call0": [fc.Implementation(qnn="direct", fuse=FUSE)],
        "call3": [
            fc.Implementation(im2col=fc.Im2Col("local", 4, k_block=16, n_block=3, workers=2))
        ],
    }
    base = extract(
        tvm.IRModule.from_expr(relay.nn.relu(conv)),
        target=host() + " -num-cores=2",
        pass_config=DOUBLE,
        per_call=choices,
        resources=d.Resources("cpp", 2, 1024),
    )
    charges = {"all/1/*->all/2/*": 2, "all/2/*->all/1/*": 3}
    db = ms.database.MemoryDatabase()
    producer, consumer, relu = (get_task(base, "graph.option1", i) for i in range(3))
    records = [
        native(db, base, producer, 4, trace=fc.fused_trace(base, producer.id)),
        native(db, base, consumer, 3, trace=fc.im2col_trace(base, consumer.id)),
        native(db, base, relu, 1),
    ]
    graph = fc.select_graph(base, records, database=db, switch_us=charges)
    assert graph.total_us == 13
    assert graph.charges == {"call3:all/1/*->all/2/*": 2, "call4:all/2/*->all/1/*": 3}
    assert graph.calls["call1"].covered == COVER
    config = space.Config(rules=("serial", "fused_local"), orders=("mn",))
    planner = tuning.create(base, budget=20, seed=3, switch_us=charges, config=config)
    proposed = next(v for v in planner.extraction.study.variants if v.id == "graph.option1")
    assert {charge.id: charge.us for charge in proposed.charges} == graph.charges
    unpaid = tuning.create(base, budget=20, seed=3, config=config)
    option = next(v for v in unpaid.extraction.study.variants if v.id == "graph.option1")
    assert {charge.id: charge.us for charge in option.charges} == dict.fromkeys(graph.charges)
    with pytest.raises(ValueError, match="unpriced switch"):
        fc.select_graph(base, records, database=db)


@pytest.mark.parametrize("baseline", ["default", "trivial"])
def test_graph_replay_excludes_disabled_control_history(baseline):
    from compiler_fixtures import native
    from space_fixtures import observation

    mod, x, ref = dense_chain()
    base = matrix(mod)
    config = space.Config(rules=("serial", "fused_local"), orders=("mn",))
    planner = tuning.create(base, budget=20, config=config, seed=3, baseline=baseline)
    ex = planner.extraction
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "graph.option3")
    candidates = planner.spaces.for_task(task.id).generate().candidates
    fused = next(c for c in candidates if c.rule == "fused_local")
    records = [observation(db, planner.spaces, fused, 7)]
    # Loading a database with cheaper but disabled controls must not enable them.
    for i in range(3):
        fixed = get_task(ex, "graph.default", i)
        trivial = get_task(ex, "graph.trivial", i)
        samples = [4e-6 if baseline == "default" else 1e-6] * 2
        records.append(fc.observe(ex, fixed.id, run_secs=samples, correct=True, launch_ok=True))
        records.append(native(db, ex, trivial, 4 if baseline == "trivial" else 1))
    report = planner.report(database=db, observations=records)
    assert report.selection.result.estimate.total_us == 7
    assert report.graph.total_us == 7
    assert report.graph.calls["call0"].covered == COVER
    choice = fc.select_graph(ex, records, database=db, baseline=baseline)
    assert choice.total_us == 7 and choice.plan.result.baseline == baseline
    assert fc.select_graph(ex, records, database=db).total_us == 3
    factory = fc.build(ex, choice, database=db)
    rebuilt = tuning.replay(base, report, database=db, expected_manifest=factory.flex_manifest)
    np.testing.assert_array_equal(execute(rebuilt, x=x)[0], ref)
