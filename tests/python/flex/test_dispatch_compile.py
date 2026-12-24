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

"""Strict Relay builds must apply the source assignment and isolate ambient history."""

import json
import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor

from compiler_fixtures import extract, fc, get_task, native, one_dense, pair_dense


@ms.utils.derived_object
class TrapDatabase(ms.database.PyDatabase):
    def __init__(self, attempts):
        self.attempts = attempts

    def unexpected(self, *args, **kwargs):
        self.attempts.append("database")
        raise AssertionError("ambient query or write")

    query_tuning_record = unexpected
    get_top_k = unexpected
    has_workload = unexpected
    get_all_tuning_records = unexpected
    commit_workload = unexpected
    commit_tuning_record = unexpected
    __len__ = unexpected


def run(factory, x, expected):
    runtime = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    runtime.set_input("x", x)
    runtime.run()
    assert runtime.get_num_outputs() == len(expected)
    for i, ref in enumerate(expected):
        np.testing.assert_array_equal(runtime.get_output(i).numpy(), ref)


def test_control_isolation_and_restoration():
    attempts = []
    mod = one_dense()
    outer = tvm.transform.PassContext(
        opt_level=3, config={"relay.backend.use_meta_schedule_dispatch": 4}
    )
    with TrapDatabase(attempts) as ambient, outer:
        ex = extract(mod)
        default = fc.build_default(ex)
        assert "flex_packed_dense" in default.get_graph_json()
        db = ms.database.MemoryDatabase()
        t = get_task(ex, "call0.trivial")
        record = native(db, ex, t, 4)
        plan = fc.select(ex, [record], database=db)
        factory = fc.build(ex, plan, database=db)
        assert "flex_packed_dense" not in factory.get_graph_json()
        with pytest.raises(ValueError):
            fc.build(ex, plan, database=ms.database.MemoryDatabase())
        assert ms.database.Database.current().same_as(ambient)
        assert tvm.transform.PassContext.current().same_as(outer)
        assert attempts == [] and len(db) == 1
    assert ms.database.Database.current() is None


@pytest.mark.parametrize("reverse", [False, True])
def test_equal_tir_different_traces_survive_final_compilation(reverse):
    mod = pair_dense()
    ex = extract(mod)
    db = ms.database.MemoryDatabase()
    ta, tb = [get_task(ex, name + ".scalar") for name in ("call0", "call1")]
    assert ta.tir == tb.tir and ta.id != tb.id
    records = [native(db, ex, ta, 2, unroll=reverse), native(db, ex, tb, 3, unroll=not reverse)]
    plan = fc.select(ex, records, database=db)
    assert plan.result.estimate.total_us == pytest.approx(5)
    factory = fc.build(ex, plan, database=db)
    graph = json.loads(factory.get_graph_json())
    outputs = [graph["nodes"][i]["attrs"]["func_name"] for i, _, _ in graph["heads"]]
    assert outputs[0] == outputs[2] != outputs[1]
    for name, unrolled in zip(outputs, (reverse, not reverse)):
        prim = next(iter(factory.function_metadata[name].tir_primfuncs.values()))
        # Lowering expands an unrolled loop. Inspect the emitted work instead of
        # looking for a schedule directive that has already been consumed.
        nodes = []
        tvm.tir.stmt_functor.post_order_visit(prim.body, nodes.append)
        loops = [int(node.extent) for node in nodes if isinstance(node, tvm.tir.For)]
        stores = sum(isinstance(node, tvm.tir.BufferStore) for node in nodes)
        assert sorted(loops) == ([4, 4, 4, 8, 8, 8] if unrolled else [3, 4, 8])
        assert stores == (6 if unrolled else 2)
    x = np.arange(24, dtype="int8").reshape(3, 8)
    w = np.arange(32, dtype="int32").reshape(4, 8)
    a = x.astype("int32") @ w.T
    run(factory, x, [a, x.astype("int32") @ (w + 1).T, a])


def test_identical_source_bytes_keep_required_independent_invocations():
    from dispatch_fixtures import PROOF

    ex = extract(pair_dense(same_weight=True), reuse_proof=PROOF)
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "call0.scalar")
    obs = native(db, ex, task, 3)
    plan = fc.select(ex, [obs], database=db)
    assert plan.result.estimate.total_us == pytest.approx(6)
    graph = json.loads(fc.build(ex, plan, database=db).get_graph_json())
    a, b, c = [i for i, _, _ in graph["heads"]]
    assert a == c and a != b
    assert graph["nodes"][a]["attrs"]["func_name"] == graph["nodes"][b]["attrs"]["func_name"]


@pytest.mark.parametrize("clip", [True, False])
def test_simplified_identity_keeps_output_buffer(clip):
    # TFLite fused ReLU can clip to the entire representable INT8 range.
    x = tvm.relay.var("x", shape=(1, 256), dtype="int8")
    expr = tvm.relay.clip(x, -128, 127) if clip else tvm.relay.cast(x, "int8")
    ex = extract(tvm.IRModule.from_expr(expr))
    task = get_task(ex, "call0.default")
    prim = ex.tasks[task.id].dispatched[0]["main"]
    assert len(prim.buffer_map) == 2
    data = np.arange(-128, 128, dtype="int8").reshape(1, 256)
    for build in (fc.build_default, fc.build_trivial):
        run(build(ex), data, [data])
