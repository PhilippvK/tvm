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

"""Direct signed QNN reductions, with canonicalized NN controls on the same graph."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms
from tvm.flex import dispatch as d

from compiler_fixtures import extract, fc, get_task, native, one_dense
from qnn_fixtures import dense, execute, host


def direct(mod, kind="llvm", **kwargs):
    return extract(
        mod, target=host(kind), per_call={"call0": [fc.Implementation(qnn="direct")]}, **kwargs
    )


def contains(ex, variant, op):
    found = []
    relay.analysis.post_order_visit(
        ex._primitives[variant, "call0"].function.body,
        lambda x: found.append(x.op.name) if isinstance(x, relay.Call) else None,
    )
    return op in found


def check(ex, op, feed, ref, correction, *, control=True):
    assert contains(ex, "graph.option1", "qnn." + op)
    assert contains(ex, "graph.base", "nn." + op)
    assert not contains(ex, "graph.base", "qnn." + op)
    choice = get_task(ex, "graph.option1")
    baseline = get_task(ex, "graph.base")
    assert baseline.canonicalize and not choice.canonicalize
    assert choice.disable_qnn_legalize == baseline.disable_qnn_legalize
    assert choice.digest != baseline.digest
    contract = choice.options["direct_qnn"]
    assert contract["correction"] == correction
    assert contract["storage"] == ("int8", "int8", "int32")
    assert d.Study.from_json(ex.study.to_json()) == ex.study
    db = ms.database.MemoryDatabase()
    obs = [native(db, ex, choice, 2), native(db, ex, baseline, 3)]
    result = fc.select_graph(ex, obs, database=db, conversion_us=0)
    assert result.total_us == 2 and result.calls["call0"].task == choice.id
    candidate = fc.build(ex, fc.GraphSelection.from_json(result.to_json()), database=db)
    assert len(candidate.flex_manifest.invocations) == 1
    for factory in (candidate, fc.build_default(ex)) if control else (candidate,):
        (actual,) = execute(factory, **feed)
        assert actual.dtype == np.dtype("int32")
        np.testing.assert_array_equal(actual, ref)


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, "offline"),
        ({"vector": True}, "offline"),
        ({"zero": 0}, "symmetric"),
        ({"zero": 0, "shared": True}, "symmetric"),
        ({"vector": True, "weight_zero": [3, -2, 0, 1, -1]}, "centered"),
        ({"dynamic": True, "weight_zero": -7}, "centered"),
    ],
)
def test_direct_dense(kind, kwargs, expected):
    mod, feed, ref = dense(**kwargs)
    ex = direct(mod, kind)
    check(ex, "dense", feed, ref, expected)
    if expected == "offline":
        p = ex._primitives["graph.option1", "call0"]
        vectors = [
            a.data.numpy()
            for a in p.arguments
            if isinstance(a, relay.Constant)
            and str(a.data.dtype) == "int32"
            and tuple(a.data.shape) == (5,)
        ]
        w = mod["main"].body.args[1].data.numpy()
        assert any(np.array_equal(v, 5 * w.astype("int64").sum(axis=1)) for v in vectors)


def test_preserving_qnn_is_independent_of_target_legalization():
    mod, feed, ref = dense(weight_zero=-4)
    for skip in [False, True]:
        ex = direct(mod, disable_qnn_legalize=skip)
        task = get_task(ex, "graph.option1")
        assert task.disable_qnn_legalize == skip
        check(ex, "dense", feed, ref, "centered")


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_direct_relay_strategy(kind):
    mod, feed, ref = dense(vector=True, weight_zero=[0, 2, -1, 3, 4])
    # Isolate the strategy itself. The FLEX planner never disables this pass globally.
    with tvm.transform.PassContext(
        opt_level=3, disabled_pass=["qnn.Legalize"], config={"tir.disable_vectorize": True}
    ):
        factory = relay.build(mod, target=host(kind))
    np.testing.assert_array_equal(execute(factory, **feed)[0], ref)


def test_invalid_qnn_options():
    with pytest.raises(ValueError, match="direct"):
        fc.Implementation(qnn="magic")
    with pytest.raises(ValueError, match="direct"):
        fc.Implementation(kernel="i8_dot", qnn="direct")
    with pytest.raises(ValueError, match="qnn.dense"):
        direct(one_dense())


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"dtype": "uint8", "zero": 4}, "signed int8"),
        ({"zero": 129}, "zero.point"),
        ({"scale": -0.1}, "scale"),
        ({"k": 33026, "m": 1, "n": 1, "zero": -128, "weight_zero": -128}, "overflow"),
    ],
)
def test_illegal_dense_fails_before_measurement(kwargs, reason):
    mod, _, _ = dense(**kwargs)
    with pytest.raises(ValueError, match=reason):
        direct(mod)


def test_direct_contract_recomputed_for_eligibility_and_replay():
    from tvm.flex.dispatch.eligibility import check_variant
    from dispatch_fixtures import find

    ex = direct(dense()[0])
    task = get_task(ex, "graph.option1")
    variant = find(ex.study.variants, "graph.option1")
    db = ms.database.MemoryDatabase()
    rec = native(db, ex, task, 1)
    picked = fc.select_graph(ex, [rec], database=db)
    wrong = dict(task.options["direct_qnn"], correction="centered")
    for stale in (
        replace(task, canonicalize=True),
        replace(task, options=dict(task.options, direct_qnn=wrong)),
    ):
        tasks = tuple(stale if t.id == task.id else t for t in ex.study.tasks)
        study = replace(ex.study, tasks=tasks)
        errors = list(
            check_variant(
                ex.assessment,
                study.snapshot.resources,
                study.regions[0],
                variant,
                {t.id: t for t in tasks},
                {c.id: c for c in ex.assessment.report.occurrences},
                {layer.occurrence_id: layer for layer in ex.assessment.layers},
            )
        )
        assert "direct_qnn" in errors
        with pytest.raises(ValueError):
            fc.build(replace(ex, study=study), picked, database=db)


def test_raw_dense_dot_has_no_inner_zero_point_loads():
    ex = direct(dense()[0])
    f = ex.tasks[get_task(ex, "graph.option1").id].dispatched[0]
    sch = tvm.tir.Schedule(f)
    dot = sch.get(sch.get_block("flex_qnn_dense"))
    assert [r.buffer.dtype for r in dot.reads] == ["int8", "int8"]
    assert isinstance(dot.body.value.b, tvm.tir.Mul)


def test_qnn_raw_shape_and_type_guards():
    from tvm import te
    from tvm.topi.flex_cpu.qnn import parameters

    i8 = te.placeholder((3, 7), dtype="int8")
    za = te.placeholder((), dtype="int32")
    sa = te.placeholder((), dtype="float32")
    with pytest.raises(ValueError, match="shape"):
        parameters([i8, i8, za, te.placeholder((4,), dtype="int32"), sa, sa], za, 3, 7)
    with pytest.raises(ValueError, match="signed int8"):
        parameters([i8, i8, za, za, sa, sa], sa, 3, 7)
    with pytest.raises(ValueError, match="epilogue"):
        parameters([i8, i8, za, za, sa, sa, za], za, 3, 7)
