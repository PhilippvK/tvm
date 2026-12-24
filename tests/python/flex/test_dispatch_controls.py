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

"""Check source coverage, offline folds and the generated executor."""

from dataclasses import replace
import json

import numpy as np
import pytest

import tvm
from tvm import relay
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor
from tvm.relay.backend import Executor, Runtime

from compiler_fixtures import CPU, dense_graph, extract, fc, get_task, native, pair_dense
from dispatch_fixtures import assessment, snapshot


def outputs(factory, data):
    mod = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    mod.run(x=data)
    return [mod.get_output(i).numpy() for i in range(mod.get_num_outputs())]


def static_views(*, alternate=False):
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = np.arange(32, dtype="int8")
    if alternate:
        # Exactly the same final bytes and shape, with different source operations.
        first = relay.reshape(relay.const(w), (4, 8))
        weight = relay.reshape(first, (4, 8))
    else:
        first = relay.reshape(relay.const(w.reshape(4, 8).T.flatten()), (8, 4))
        weight = relay.transpose(first)
    a = relay.nn.dense(x, weight, out_dtype="int32")
    b = relay.nn.dense(x, weight, out_dtype="int32")
    return tvm.IRModule.from_expr(relay.Tuple([a, b, a]))


def test_shared_offline_views_preserve_original_ids_and_zero_runtime_cost():
    mod = static_views()
    original = snapshot(assessment(mod))
    group = fc.Group(
        "left", ("call2",), [fc.Alternative("multi", [fc.Implementation("i8_multi4")])]
    )
    ex = extract(mod, groups=[group])
    src = ex.source
    assert src.digest == original.source
    assert set(src.folded) == {"call0", "call1"}
    assert src.preserved == {"call2": "call0", "call3": "call1"}
    assert [port.source for port in src.outputs] == ["call2", "call3", "call2"]
    assert {link.calls for link in ex.links} == {("call2",), ("call3",)}
    assert len(ex.study.regions) == 2
    assert src.folded["call1"] == ex.assessment.report.occurrences[0].weight.constant_id
    task = get_task(ex, "left.multi")
    other = get_task(ex, "call3.scalar")
    db = ms.database.MemoryDatabase()
    obs = [native(db, ex, task, 2, trace=fc.kernel_trace(ex, task.id)), native(db, ex, other, 1)]
    plan = fc.Selection.from_json(fc.select(ex, obs, database=db).to_json())
    assert plan.source == src
    assert set(plan.assignments) == {"call2", "call3"}
    assert plan.assignments["call2"].variant == "left.multi"
    assert plan.result.estimate.total_us == pytest.approx(3)
    factory = fc.build(ex, plan, database=db)
    assert "flex_packed_dense" in factory.get_graph_json()
    assert "transpose" not in factory.get_graph_json()
    assert [i.call for i in factory.flex_manifest.invocations] == ["call2", "call3"]
    assert factory.flex_manifest.source == src
    forged = replace(src, folded=dict(src.folded, call1="different"))
    with pytest.raises(ValueError, match="stale"):
        fc.build(ex, replace(plan, source=forged), database=db)
    with pytest.raises(ValueError, match="stale"):
        fc.build_default(replace(ex, source=forged))
    data = np.arange(24, dtype="int8").reshape(3, 8) - 7
    expected = data.astype("int32") @ np.arange(32, dtype="int32").reshape(4, 8).T
    for actual in outputs(factory, data):
        np.testing.assert_array_equal(actual, expected)
    alternate = extract(static_views(alternate=True), groups=[group])
    assert alternate.source.digest != src.digest
    assert alternate.study.snapshot.source == ex.study.snapshot.source
    with pytest.raises(ValueError, match="stale"):
        fc.build(alternate, plan, database=db)
    assert fc.select(alternate, obs, database=db).result.estimate.unresolved
    with pytest.raises(ValueError, match="folded"):
        extract(mod, groups=[replace(group, calls=("call1",))])


def test_unexplained_dead_work_is_rejected_before_extraction():
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = relay.const(np.zeros((4, 8), "int8"))
    unused = relay.var("unused", shape=(3, 4), dtype="int32")
    body = relay.Let(unused, relay.nn.dense(x, w, out_dtype="int32"), relay.nn.relu(x))
    with pytest.raises(ValueError, match="unreachable|unused"):
        extract(tvm.IRModule.from_expr(body))


@pytest.mark.parametrize("aot", [False, True, "unpacked"])
def test_invocation_proof_for_distinct_calls_and_a_reused_output(aot):
    opts = (
        dict(
            target="c -device=flex_cpu -profile=portable_crt -intrinsics=portable_multi_dotp",
            runtime=Runtime("crt", {"system-lib": True}),
            executor=Executor(
                "aot", {"interface-api": "c", "unpacked-api": True} if aot == "unpacked" else {}
            ),
        )
        if aot
        else {}
    )
    ex = extract(pair_dense(), **opts)
    factory = fc.build_default(ex)
    manifest = factory.flex_manifest
    assert fc.Manifest.from_json(manifest.to_json()) == manifest
    assert manifest.source == ex.source
    assert manifest.snapshot == ex.study.snapshot
    assert len(manifest.invocations) == 2
    a, b = manifest.invocations
    assert a.call == "call0" and b.call == "call1"
    assert a.code == b.code and a.task != b.task
    assert a.inputs[0] == b.inputs[0] and a.inputs[1] != b.inputs[1]
    assert [out.source for out in manifest.outputs] == ["call0", "call1", "call0"]
    assert a.record is None and b.record is None
    assert all(v.symbol in factory.function_metadata for v in (a, b))
    if not aot:
        assert a.symbol == b.symbol
        graph = json.loads(factory.get_graph_json())
        actual = [node["attrs"]["func_name"] for node in graph["nodes"] if node["op"] == "tvm_op"]
        assert actual == [a.symbol, b.symbol]


def test_three_handover_shapes_and_scalar_reference():
    mod = dense_graph(handover=True)
    data = ((np.arange(24) * 17 + 73) % 256 - 128).astype("int8").reshape(3, 8)
    weights = ((np.arange(32) * 5 + 3) % 17 - 8).astype("int32").reshape(4, 8)
    expected = [data @ weights.T, data @ weights[:3].T, data[:, :7] @ weights[:, :7].T]
    ex = extract(mod)
    db = ms.database.MemoryDatabase()
    keys = ("call0.i8_multi4", "call1.i8_dot4", "call2.scalar", "call3.scalar")
    observations = []
    for i, key in enumerate(keys, 1):
        task = get_task(ex, key)
        trace = fc.kernel_trace(ex, task.id) if task.kernel else None
        observations.append(native(db, ex, task, i, trace=trace))
    plan = fc.select(ex, observations, database=db)
    assert plan.result.estimate.total_us == pytest.approx(10)
    planned = fc.build(ex, plan, database=db)
    assert [x.record for x in planned.flex_manifest.invocations] == [o.id for o in observations]
    scalar = fc.build_default(extract(mod, target=CPU.split(" -intrinsics")[0]))
    with tvm.transform.PassContext(opt_level=3):
        ordinary = relay.build(mod, target=CPU)
    for factory in (planned, fc.build_default(ex), scalar, ordinary):
        actual = outputs(factory, data)
        assert len(actual) == len(expected)
        for out, ref in zip(actual, expected):
            np.testing.assert_array_equal(out, ref)


@pytest.mark.parametrize("damage", ["missing", "extra", "wrong", "weight", "output"])
def test_unexplained_executable_change_is_rejected(monkeypatch, damage):
    original = relay.build_module._build_prepared

    def corrupt(*args, **kwargs):
        factory = original(*args, **kwargs)
        graph = json.loads(factory.get_graph_json())
        index = next(i for i, node in enumerate(graph["nodes"]) if node["op"] == "tvm_op")
        if damage == "missing":
            graph["nodes"].pop(index)
        elif damage == "extra":
            graph["nodes"].append(graph["nodes"][index])
        elif damage == "weight":
            graph["nodes"][index]["inputs"][1] = graph["nodes"][-1]["inputs"][1]
        elif damage == "output":
            graph["heads"][0] = graph["heads"][1]
        else:
            graph["nodes"][index]["attrs"]["func_name"] = "forged"
        factory.graph_json = json.dumps(graph)
        return factory

    monkeypatch.setattr(relay.build_module, "_build_prepared", corrupt)
    with pytest.raises(ValueError, match="invocation"):
        fc.build_default(extract(pair_dense()))


def test_fixed_assignment_replay_without_timing_records():
    ex = extract(pair_dense())
    first = fc.build_default(ex)
    saved = fc.Manifest.from_json(first.flex_manifest.to_json())
    again = fc.build_default(extract(pair_dense()), replay=saved)
    assert again.flex_manifest == saved
    assert all(r.record is None for r in saved.invocations)
    data = np.arange(24, dtype="int8").reshape(3, 8)
    for left, right in zip(outputs(first, data), outputs(again, data)):
        np.testing.assert_array_equal(left, right)

    changed = replace(saved.snapshot.resources, provider="other")
    with pytest.raises(ValueError, match="stale"):
        fc.build_default(
            ex, replay=replace(saved, snapshot=replace(saved.snapshot, resources=changed))
        )
    a, b = saved.invocations
    for bad in (
        replace(a, task=b.task),
        replace(a, variant="call0.trivial"),
        replace(a, record="unverified"),
        replace(a, code="wrong"),
        replace(a, symbol="other"),
    ):
        with pytest.raises(ValueError, match="fixed"):
            fc.build_default(ex, replay=replace(saved, invocations=(bad, b)))
    with pytest.raises(ValueError, match="stale"):
        fc.build_default(extract(pair_dense(same_weight=True)), replay=saved)
