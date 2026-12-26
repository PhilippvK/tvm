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

"""An exclusive QNN epilogue may be measured and selected once, or split at both edges."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms
from tvm.flex import dispatch as d

from compiler_fixtures import extract, fc, get_task, native
from dispatch_fixtures import find
from qnn_fixtures import DOUBLE, chain, dense_chain, execute, host

FUSE = "bias_requantize"
COVER = ("call0", "call1", "call2")


def matrix(mod, kind="llvm", *, config=DOUBLE, **kwargs):
    choices = [
        fc.Implementation(qnn="direct"),
        fc.Implementation(fuse=FUSE),
        fc.Implementation(qnn="direct", fuse=FUSE),
    ]
    return extract(
        mod, target=host(kind), per_call={"call0": choices}, pass_config=config, **kwargs
    )


def test_control_ties_and_quarter():
    mod, x, ref = dense_chain()
    assert ref.min() == -128 and ref.max() == 127
    ex = extract(mod, target=host(), pass_config=DOUBLE)
    np.testing.assert_array_equal(execute(fc.build_default(ex), x=x)[0], ref)


def test_fusion_coverage_and_policy_identity():
    ex = matrix(dense_chain()[0])
    assert d.Study.from_json(ex.study.to_json()) == ex.study
    for name in ("default", "trivial", "base", "option1"):
        assert [s.calls for s in find(ex.study.variants, "graph." + name).steps] == [
            (c,) for c in COVER
        ]
    for name in ("graph.option2", "graph.option3"):
        (step,) = find(ex.study.variants, name).steps
        task = get_task(ex, name)
        assert step.calls == COVER and step.count == 1
        assert task.canonicalize == (name == "graph.option2")
        assert len(task.bindings) == 3
        assert task.options["fusion"]["kind"] == FUSE
        assert task.options["fusion"]["double_rounding"]
        assert task.id in ex.search_tasks
        (link,) = [l for l in ex.links if l.variant == name]
        assert link.calls == COVER and link.count == 1
        mod = ex.tasks[task.id].dispatched[0]
        assert "q_multiply_shift" in mod.script()
        assert ("flex_qnn_dense" in mod.script()) == (name == "graph.option3")
    assert (
        len({get_task(ex, "graph." + n).digest for n in ("base", "option1", "option2", "option3")})
        == 4
    )


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("kwargs", [{}, {"shared": True, "reverse": True}, {"one_scale": True}])
def test_fused_execution_and_split_control(kind, direct, kwargs):
    mod, x, ref = dense_chain(**kwargs)
    ex = matrix(mod, kind)
    name = "graph.option3" if direct else "graph.option2"
    task = get_task(ex, name)
    db = ms.database.MemoryDatabase()
    rec = native(db, ex, task, 7)
    selected = fc.select_graph(ex, [rec], database=db)
    assert selected.total_us == 7 and not selected.charges
    assert {pick.task for pick in selected.calls.values()} == {task.id}
    assert selected.peak_bytes == ref.nbytes + selected.calls["call0"].temporary_bytes
    saved = fc.GraphSelection.from_json(selected.to_json())
    factory = fc.build(ex, saved, database=db)
    (invocation,) = factory.flex_manifest.invocations
    assert invocation.call == "call0" and invocation.covered == COVER
    assert invocation.record == rec.id and invocation.epilogue is None
    assert factory.flex_manifest == fc.Manifest.from_json(factory.flex_manifest.to_json())
    assert factory.flex_manifest.outputs[0].source == "call2"
    np.testing.assert_array_equal(execute(factory, x=x)[0], ref)
    np.testing.assert_array_equal(execute(fc.build_default(ex), x=x)[0], ref)


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"expose": "input"}, "exclusive"),
        ({"expose": "bias"}, "exclusive"),
        ({"dynamic_bias": True}, "constant bias"),
        ({"bias_value": 2 ** 31 - 1}, "overflow"),
    ],
)
def test_reject_unsafe_epilogue(kwargs, reason):
    mod, _, _ = dense_chain(**kwargs)
    with pytest.raises(ValueError, match=reason):
        matrix(mod)
    # Such sources still have their original split route.
    ex = extract(mod, target=host(), pass_config=DOUBLE)
    assert len(ex.assessment.report.occurrences) == 3


def test_reject_wrong_pattern():
    from qnn_fixtures import dense

    with pytest.raises(ValueError, match="bias_requantize"):
        matrix(dense()[0])
    with pytest.raises(ValueError, match="fusion"):
        fc.Implementation(fuse="unknown")


def convolution_columns(kind="llvm", **kwargs):
    mod, x, refs = chain(**kwargs)
    report = extract(mod, target=host(kind), pass_config=DOUBLE).assessment.report
    first = report.workloads[report.occurrences[0].workload_id]
    last = report.workloads[report.occurrences[3].workload_id]
    out = d.conv_layout(first, "NHWC", "OHWI", "NCHW")
    inp = d.conv_layout(last, "NCHW", "OIHW", "NHWC")
    choices = {
        "call0": [
            fc.Implementation(layout=out),
            fc.Implementation(layout=out, qnn="direct", fuse=FUSE),
            fc.Implementation(layout=out, fuse=FUSE),
            fc.Implementation(qnn="direct", fuse=FUSE),
        ],
        "call3": [fc.Implementation(layout=inp), fc.Implementation(layout=inp, qnn="direct")],
    }
    return extract(mod, target=host(kind), per_call=choices, pass_config=DOUBLE), x, refs


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("option", ["graph.option2", "graph.option3"])
def test_mixed_convolution_chain(kind, option):
    ex, x, (ref,) = convolution_columns(kind)
    db = ms.database.MemoryDatabase()
    first = get_task(ex, option)
    # The canonical fused column initially had an incompatible, unmodified consumer.
    # Independent selection can use the NCHW input alternative of either column.
    last = get_task(ex, "graph.option2", 1)
    records = [native(db, ex, first, 4), native(db, ex, last, 3)]
    result = fc.select_graph(ex, records, database=db)
    assert result.total_us == 7 and not result.charges
    assert [p.covered for p in result.calls.values()].count(COVER) == 3
    assert not result.calls["call1"].temporary_bytes
    assert not result.calls["call2"].temporary_bytes
    assert result.plan.assignments["call0"].packing_key
    assert result.plan.assignments["call1"].packing_key is None
    built = fc.build(ex, result, database=db)
    anchor, depth = built.flex_manifest.invocations
    assert anchor.covered == COVER
    assert depth.inputs[0].source == "call2"
    assert depth.call == "call3" and depth.covered is None
    np.testing.assert_array_equal(execute(built, x=x)[0], ref)


def test_fused_result_at_two_consumers_and_public_boundary():
    ex, x, refs = convolution_columns(expose=True)
    db = ms.database.MemoryDatabase()
    tasks = [get_task(ex, "graph.option2"), get_task(ex, "graph.base", 3)]
    records = [native(db, ex, t, 2) for t in tasks]
    edge = "call2.0:NCHW->NHWC"
    result = fc.select_graph(ex, records, database=db, conversion_us={edge: 9})
    assert result.charges == {edge: 9} and result.total_us == 13
    built = fc.build(ex, result, database=db)
    assert len(built.flex_manifest.invocations) == 3
    for actual, ref in zip(execute(built, x=x), refs):
        np.testing.assert_array_equal(actual, ref)


def test_dynamic_program_matches_exhaustive_split_or_fused_reference():
    ex, x, (ref,) = convolution_columns()
    # Enumerate 2^4 independent split layouts and 3 fused anchors x 2 consumers.
    # Positions encode NCHW with 1 and NHWC with 0. Costs are invented microseconds.
    tasks = [[get_task(ex, vid, i) for i in range(4)] for vid in ("graph.base", "graph.option1")]
    fused = [(get_task(ex, "graph.option" + str(i)), view) for i, view in ((2, 1), (3, 1), (4, 0))]
    paths = []
    for views in product((0, 1), repeat=4):
        ids = [tasks[v][i].id for i, v in enumerate(views)]
        paths.append((ids, sum(a != b for a, b in zip(views, views[1:]))))
    for (task, output), consumer in product(fused, (0, 1)):
        paths.append(([task.id, tasks[consumer][3].id], int(output != consumer)))
    assert len(paths) == 22
    rng = np.random.default_rng(719)
    wins = set()
    for iteration in range(4):
        db = ms.database.MemoryDatabase()
        costs = {t.id: float(rng.uniform(1, 5)) for row in tasks for t in row}
        costs.update(
            {
                t.id: float(rng.uniform(7, 15) if iteration % 2 else rng.uniform(2, 6))
                for t, _ in fused
            }
        )
        records = [native(db, ex, t, costs[t.id]) for t in ex.study.tasks if t.id in costs]
        for penalty in (0.125, 0.5, 4):
            expected, ids, copies = min(
                (sum(costs[i] for i in ids) + penalty * n, ids, n) for ids, n in paths
            )
            result = fc.select_graph(ex, records, database=db, conversion_us=penalty)
            assert result.total_us == pytest.approx(expected)
            assert len(result.charges) == copies
            selected = [s.task for s in result.plan.result.study.variants[0].steps]
            assert selected == ids
            wins.add(len(ids))
    assert wins == {2, 4}


def test_group_and_graph_coverage_replay_refuse_stale_policy():
    mod, x, ref = dense_chain()
    group = fc.Group(
        "dense", COVER, (fc.Alternative("one", (fc.Implementation(qnn="direct", fuse=FUSE),)),)
    )
    ex = extract(mod, target=host(), groups=(group,), pass_config=DOUBLE)
    db = ms.database.MemoryDatabase()
    rec = native(db, ex, get_task(ex, "dense.one"), 1)
    chosen = fc.select(ex, [rec], database=db)
    assert chosen.result.estimate.total_us == 1
    assert {a.record for a in chosen.assignments.values()} == {rec.id}
    built = fc.build(ex, chosen, database=db)
    np.testing.assert_array_equal(execute(built, x=x)[0], ref)
    (invocation,) = built.flex_manifest.invocations
    with pytest.raises(ValueError, match="coverage"):
        replace(invocation, covered=("call0", "call1", "call1"))
    other = extract(mod, target=host(), groups=(group,), pass_config={})
    with pytest.raises(ValueError, match="stale"):
        fc.build(other, chosen, database=db)


def test_graph_replay_rejects_changed_coverage_and_policy():
    mod, _, _ = dense_chain()
    ex = matrix(mod)
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "graph.option3")
    result = fc.select_graph(ex, [native(db, ex, task, 1)], database=db)
    calls = dict(result.calls)
    calls["call1"] = replace(calls["call1"], covered=None)
    with pytest.raises(ValueError, match="stale|reproduce"):
        fc.build(ex, replace(result, calls=calls), database=db)
    with pytest.raises(ValueError, match="stale|reproduce|route"):
        fc.build(matrix(mod, config={}), result, database=db)
