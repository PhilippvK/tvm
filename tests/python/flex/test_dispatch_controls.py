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

"""Preserve source identity across verified offline folds."""

from dataclasses import replace

import numpy as np
import pytest

import tvm
from tvm import relay
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor

from compiler_fixtures import extract, fc, get_task, native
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
