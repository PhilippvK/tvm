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

"""Two physical convolution assignments with identical TIR sets and different source maps."""

from dataclasses import replace
import json

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, relay
from tvm.contrib import graph_executor
from tvm.flex import dispatch as d

from compiler_fixtures import CPU, PROOF, extract, fc, get_task, native
from dispatch_fixtures import FLOAT, FORMATS, assessment, conv_graph, find


SCALAR = CPU.split(" -intrinsics")[0]


def choices(mod, labels, *, prefer=None, kernels=None):
    a = assessment(mod)
    calls = a.report.occurrences
    options = []
    for label in labels:
        impl = []
        for i, (occ, layout) in enumerate(zip(calls, label)):
            work = a.report.workloads[occ.workload_id]
            spec = d.conv_layout(work, *FORMATS[layout])
            kernel = None if kernels is None else kernels.get((label, i))
            impl.append(fc.Implementation(kernel=kernel, layout=spec))
        options.append(fc.Alternative(label, tuple(impl), priority=10 if label == prefer else 0))
    return (fc.Group("chain", tuple(c.id for c in calls), options),)


def observations(ex, db, prices):
    seen = {}
    for v in ex.study.variants:
        if v.control:
            continue
        label = v.id.split(".")[1]
        for i, step in enumerate(v.steps):
            task = get_task(ex, v.id, i)
            if task.id not in seen:
                trace = fc.kernel_trace(ex, task.id) if task.kernel else None
                seen[task.id] = native(db, ex, task, prices[i][label[i]], trace=trace)
    return list(seen.values())


def conv(data, n, offset):
    w = ((np.arange(4 * n) + offset) % 5 - 2).astype("float32").reshape(n, 4)
    return np.einsum("nchw,oc->nohw", data, w)


def run_layout(factory, expected_edges, equal=False, branch=False):
    graph = json.loads(factory.get_graph_json())
    names = [node["attrs"]["func_name"] for node in graph["nodes"] if node["op"] == "tvm_op"]
    assert sum("layout_transform" in name for name in names) == expected_edges
    assert sum(i.call is None for i in factory.flex_manifest.invocations) == expected_edges
    x = np.arange(24, dtype="float32").reshape(1, 4, 2, 3) - 7
    a = conv(x, 4, 0)
    expected = [conv(a, 4 if equal else 8, 2)]
    if branch:
        expected.append(conv(a, 8, 3))
    rt = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    rt.run(data=x)
    for i, ref in enumerate(expected):
        np.testing.assert_allclose(rt.get_output(i).numpy(), ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("price,expected,cost", [(2, "XX", 9), (0.5, "YX", 7)])
def test_costed_physical_alternatives(price, expected, cost):
    mod = conv_graph()
    original = tvm.ir.save_json(mod)
    groups = choices(mod, ("XX", "XY", "YX", "YY"))
    ex = extract(mod, target=SCALAR, groups=groups, numerical=FLOAT, conversion_us=price)
    db = ms.database.MemoryDatabase()
    obs = observations(ex, db, [{"X": 5, "Y": 2}, {"X": 4, "Y": 5}])
    plan = fc.select(ex, obs, database=db)
    assert plan.result.estimate.total_us == pytest.approx(cost)
    assert plan.result.regions[0].winner == "chain." + expected
    edges = find(ex.study.variants, "chain." + expected).charges
    assert {edge.id for edge in edges} <= set(ex.edge_tasks)
    factory = fc.build(ex, plan, database=db)
    run_layout(factory, len(edges))
    assert tvm.ir.save_json(mod) == original
    with pytest.raises(ValueError, match="layout"):
        extract(mod, target=SCALAR, groups=groups, numerical=FLOAT, desired_layout="NCHW")


def test_opposite_equal_keys_and_unknown_edge_prices():
    mod = conv_graph(equal=True)
    keys = []
    for label in ("XY", "YX"):
        groups = choices(mod, ("XY", "YX"), prefer=label)
        ex = extract(
            mod, target=SCALAR, groups=groups, numerical=FLOAT, conversion_us=1, reuse_proof=PROOF
        )
        db = ms.database.MemoryDatabase()
        obs = observations(ex, db, [{"X": 5, "Y": 2}] * 2)
        assert len(obs) == 2
        keys.append({t.tir for t in ex.study.tasks})
        plan = fc.select(ex, obs, database=db)
        assert plan.result.regions[0].winner == "chain." + label
        assert [plan.result.tasks_for(f"call{i}")[0].layout.data for i in range(2)] == [
            FORMATS[f][0] for f in label
        ]
        factory = fc.build(ex, plan, database=db)
        run_layout(factory, 2, equal=True)
        graph = json.loads(factory.get_graph_json())
        ops = [node["attrs"]["func_name"] for node in graph["nodes"] if node["op"] == "tvm_op"]
        assert ("layout_transform" in ops[0]) == (label == "YX")
    assert keys[0] == keys[1]
    unknown = extract(mod, target=SCALAR, groups=groups, numerical=FLOAT, reuse_proof=PROOF)
    assert fc.select(unknown, obs, database=db).result.estimate.total_us is None


def test_one_view_for_two_consumers():
    mod = conv_graph(branch=True)
    groups = choices(mod, ("XYY",))
    ex = extract(mod, target=SCALAR, groups=groups, numerical=FLOAT, conversion_us=1)
    db = ms.database.MemoryDatabase()
    obs = observations(ex, db, [{"X": 1}, {"Y": 2}, {"Y": 3}])
    plan = fc.select(ex, obs, database=db)
    assert plan.result.estimate.total_us == pytest.approx(9)
    assert len(ex.edge_tasks) == 3
    run_layout(fc.build(ex, plan, database=db), 3, branch=True)


def test_transformed_kernel_requires_new_layout_evidence():
    mod = conv_graph()
    groups = choices(mod, ("YX",), kernels={("YX", 0): "f32_dot4"})
    ex = extract(mod, groups=groups, numerical=FLOAT, conversion_us=1)
    assert ex.assessment.layers[0].selected is None
    t = get_task(ex, "chain.YX")
    assert t.kernel.id == "f32_dot4" and t.layout.data == "NHWC" and t.packing
    db = ms.database.MemoryDatabase()
    obs = observations(ex, db, [{"Y": 1}, {"X": 2}])
    plan = fc.select(ex, obs, database=db)
    assert plan.result.estimate.total_us == pytest.approx(5)
    run_layout(fc.build(ex, plan, database=db), 2)
    invalid = choices(mod, ("XY",), kernels={("XY", 0): "f32_dot4"})
    with pytest.raises(ValueError, match="layout"):
        extract(mod, groups=invalid, numerical=FLOAT, conversion_us=1)


@pytest.mark.parametrize("groups,connectivity", [(2, "grouped"), (4, "depthwise")])
def test_group_connectivity_is_independent_of_pointwise(groups, connectivity):
    x = relay.var("data", shape=(1, 4, 2, 3))
    w = np.arange(8 * (4 // groups), dtype="float32").reshape(8, 4 // groups, 1, 1)
    mod = tvm.IRModule.from_expr(
        relay.nn.conv2d(x, relay.const(w), groups=groups, channels=8, kernel_size=(1, 1))
    )
    ex = extract(mod, numerical=FLOAT)
    work = next(iter(ex.assessment.report.workloads.values()))
    facts = d.conv_geometry(work)
    assert facts.pointwise and facts.connectivity == connectivity
    assert all(t.kernel is None for t in ex.study.tasks)
    rt = graph_executor.GraphModule(fc.build_default(ex)["default"](tvm.cpu()))
    data = np.arange(24, dtype="float32").reshape(1, 4, 2, 3)
    rt.run(data=data)
    ref = np.concatenate(
        [
            np.einsum("nchw,oc->nohw", a, b[:, :, 0, 0])
            for a, b in zip(np.split(data, groups, axis=1), np.split(w, groups, axis=0))
        ],
        axis=1,
    )
    np.testing.assert_array_equal(rt.get_output(0).numpy(), ref)


def test_tiny_component_of_large_alternative_stays_in_search():
    x = relay.var("x", shape=(1, 4), dtype="int8")
    outputs = [
        relay.nn.dense(x, relay.const(np.ones((n, 4), dtype="int8")), out_dtype="int32")
        for n in (1, 32)
    ]
    mod = tvm.IRModule.from_expr(relay.Tuple(outputs))
    small = extract(mod, target=SCALAR)
    assert get_task(small, "call0.scalar").id not in small.search_tasks
    group = fc.Group(
        "both", ("call0", "call1"), (fc.Alternative("scalar", (fc.Implementation(),) * 2),)
    )
    ex = extract(mod, target=SCALAR, groups=[group])
    assert len(ex.search_tasks) == 2
    assert get_task(ex, "both.scalar", 0).id in ex.search_tasks
    with pytest.raises(ValueError, match="overlap"):
        extract(mod, target=SCALAR, groups=[group, group])
    with pytest.raises(ValueError, match="order"):
        extract(mod, target=SCALAR, groups=[replace(group, calls=group.calls[::-1])])


def test_reject_stale_layout_axes_and_wrong_transition_ids():
    mod = conv_graph()
    (group,) = choices(mod, ("YX",))
    (opt,) = group.alternatives
    first, second = opt.implementations
    bad = replace(first, layout=replace(first.layout, axes={"weight": (0,)}))
    forged = replace(group, alternatives=[replace(opt, implementations=(bad, second))])
    with pytest.raises(ValueError, match="qnn_axis"):
        extract(mod, numerical=FLOAT, groups=[forged])
    with pytest.raises(ValueError, match="unknown conversion"):
        extract(mod, numerical=FLOAT, groups=[group], conversion_us={"wrong": 1})
