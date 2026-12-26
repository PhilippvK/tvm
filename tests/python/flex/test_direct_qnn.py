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


@pytest.mark.parametrize("kind", ["c", "llvm"])
@pytest.mark.parametrize(
    "groups,split,point,dynamic,zero",
    [
        (1, False, False, False, -5),
        (1, False, True, False, 0),
        (2, False, False, False, 17),
        (4, False, False, False, -128),
        (4, True, False, False, 127),
        (1, False, False, True, 3),
    ],
)
def test_direct_conv(kind, groups, split, point, dynamic, zero):
    from spatial_fixtures import sample

    mod, feed, ref = sample(
        groups=groups, split=split, point=point, zero=zero, dynamic=dynamic, batch=2
    )
    ex = direct(mod, kind)
    scheme = "centered" if dynamic else "offline" if zero else "symmetric"
    check(ex, "conv2d", feed, ref, scheme)
    policy = get_task(ex, "graph.option1").options["direct_qnn"]
    assert policy["padding"] == ("prepad" if scheme == "offline" else "guard")


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("groups,impl_layout", [(1, "OHWI"), (3, "HWOI")])
def test_per_channel_weight_offsets_and_mixed_output(kind, groups, impl_layout):
    # Unequal odd extents catch axis confusion independently of numerical agreement.
    rng = np.random.default_rng(116)
    x = rng.integers(-128, 128, (1, 5, 7, 3), dtype="int8")
    oc = 5 if groups == 1 else 3
    w = rng.integers(-128, 128, (oc, 3 // groups, 3, 3), dtype="int8")
    zw = np.arange(oc, dtype="int32") - 2
    c = relay.const
    out = relay.qnn.op.conv2d(
        relay.var("x", shape=x.shape, dtype="int8"),
        c(w),
        c(-7),
        c(zw),
        c(0.1),
        c(np.linspace(0.1, 0.5, oc, dtype="float32")),
        data_layout="NHWC",
        kernel_layout="OIHW",
        out_layout="NCHW",
        kernel_size=(3, 3),
        padding=(1, 1),
        groups=groups,
        channels=oc,
        out_dtype="int32",
    )
    mod = tvm.IRModule.from_expr(out)
    ref = np.zeros((1, oc, 5, 7), dtype="int64")
    for o in range(oc):
        for h in range(5):
            for col in range(7):
                for ic in range(3 // groups):
                    for dy in range(3):
                        for dx in range(3):
                            y, xp = h + dy - 1, col + dx - 1
                            if 0 <= y < 5 and 0 <= xp < 7:
                                val = int(x[0, y, xp, ic + o // (oc // groups) * (3 // groups)])
                                ref[0, o, h, col] += (val + 7) * (
                                    int(w[o, ic, dy, dx]) - int(zw[o])
                                )
    base = extract(mod, target=host(kind))
    work = next(iter(base.assessment.report.workloads.values()))
    impl = fc.Implementation(qnn="direct", layout=d.conv_layout(work, "NHWC", impl_layout, "NCHW"))
    ex = extract(mod, target=host(kind), per_call={"call0": [impl]})
    check(ex, "conv2d", {"x": x}, ref, "centered")


@pytest.mark.parametrize("kernel", ["OIHW", "IOHW", "HWIO", "HWOI", "OHWI"])
def test_split_multiplier_preserves_channel_order_across_kernel_layouts(kernel):
    from spatial_fixtures import sample

    mod, feed, ref = sample(groups=4, split=True, zero=-6)
    base = extract(mod, target=host())
    work = next(iter(base.assessment.report.workloads.values()))
    impl = fc.Implementation(qnn="direct", layout=d.conv_layout(work, "NCHW", kernel))
    ex = extract(mod, target=host(), per_call={"call0": [impl]})
    check(ex, "conv2d", feed, ref, "offline")


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_per_layer_direct_and_canonical(kind):
    from qnn_fixtures import chain, DOUBLE

    mod, x, refs = chain()
    report = extract(mod, target=host(kind), pass_config=DOUBLE).assessment.report
    choices = {}
    for i, layout in [(0, ("NHWC", "OHWI", "NCHW")), (3, ("NCHW", "HWIO", "NHWC"))]:
        call = report.occurrences[i]
        spec = d.conv_layout(report.workloads[call.workload_id], *layout)
        choices[call.id] = [fc.Implementation(layout=spec, qnn=qnn) for qnn in (None, "direct")]
    ex = extract(mod, target=host(kind), per_call=choices, pass_config=DOUBLE)
    for first, last in [(1, 2), (2, 1), (2, 2)]:
        db = ms.database.MemoryDatabase()
        records = [
            native(db, ex, get_task(ex, "graph.option" + str(v), i), 1)
            for i, v in enumerate([first, 1, 1, last])
        ]
        picked = fc.select_graph(ex, records, database=db)
        assert not picked.charges and picked.total_us == 4
        built = fc.build(ex, picked, database=db)
        assert len(built.flex_manifest.invocations) == 4
        np.testing.assert_array_equal(execute(built, x=x)[0], refs[0])


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_direct_relay_conv_strategy(kind):
    from spatial_fixtures import sample

    mod, feed, ref = sample(groups=2, zero=-13)
    with tvm.transform.PassContext(
        opt_level=3, disabled_pass=["qnn.Legalize"], config={"tir.disable_vectorize": True}
    ):
        factory = relay.build(mod, target=host(kind))
    np.testing.assert_array_equal(execute(factory, **feed)[0], ref)


def test_padded_correction_temporary_is_priced():
    from spatial_fixtures import sample

    mod, _, ref = sample(zero=-3)
    ex = direct(mod)
    db = ms.database.MemoryDatabase()
    rec = native(db, ex, get_task(ex, "graph.option1"), 1)
    pick = fc.select_graph(ex, [rec], database=db)
    temporary = pick.calls["call0"].temporary_bytes
    assert temporary >= 4 * 7 * 12
    assert pick.peak_bytes == ref.size * 4 + temporary
    with pytest.raises(ValueError, match="workspace"):
        fc.select_graph(ex, [rec], database=db, workspace_bytes=pick.peak_bytes - 1)


def test_canonical_qnn_diagnoses_unsupported_filter_permutation():
    from spatial_fixtures import sample

    mod, _, _ = sample(zero=-3)
    report = extract(mod, target=host()).assessment.report
    work = next(iter(report.workloads.values()))
    impl = fc.Implementation(layout=d.conv_layout(work, "NCHW", "IOHW"))
    with pytest.raises(ValueError, match="canonical.*IOHW"):
        extract(mod, target=host(), per_call={"call0": [impl]})
