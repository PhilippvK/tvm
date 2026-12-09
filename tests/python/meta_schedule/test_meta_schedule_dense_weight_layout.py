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
"""Regression for replaying a rank-preserving constant-weight layout rewrite."""
import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, relay
from tvm.contrib import graph_executor


@pytest.mark.parametrize("k", [8, 16])
def test_dense_weight_transpose_replay(k, tmp_path):
    target = tvm.target.Target("llvm -num-cores=1")
    weight = np.arange(8 * k, dtype="float32").reshape(8, k)
    x = relay.var("x", shape=(1, k))
    mod = tvm.IRModule.from_expr(relay.Function([x], relay.nn.dense(x, relay.const(weight))))
    mod = mod.with_attr("executor", relay.backend.Executor("graph", {"link-params": True}))
    task, = ms.relay_integration.extract_tasks(mod, target, {})
    prim = task.dispatched[0]
    sch = tvm.tir.Schedule(prim)
    block = sch.get_block("T_matmul_NT")
    sch.decompose_reduction(block, sch.get_loops(block)[-1])
    block = sch.get_block("T_matmul_NT_update")
    idx = next(i for i, read in enumerate(sch.get(block).reads)
               if len(read.buffer.shape) == 2 and int(read.buffer.shape[0]) == 8)
    cache = sch.cache_read(block, idx, "global")
    sch.annotate(cache, "meta_schedule.layout_rewrite_preproc", True)
    transpose = tvm.tir.IndexMap.from_func(lambda n, r: (r, n), inverse_index_map=lambda r, n: (n, r))
    sch.transform_layout(block, ("read", idx), transpose)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path), module_equality="ignore-ndarray")
    db.commit_tuning_record(ms.database.TuningRecord(sch.trace, db.commit_workload(prim),
                                                     [1.0], target))
    lib = ms.relay_integration.compile_relay(db, mod, target, {}, pass_config={
        "relay.backend.use_meta_schedule": True,
        "relay.backend.tir_converter": "default",
        "relay.backend.use_meta_schedule_dispatch": 4,
    })
    graph = graph_executor.GraphModule(lib["default"](tvm.cpu()))
    for i, row in enumerate(np.eye(k, dtype="float32")):
        graph.set_input("x", row[None, :])
        graph.run()
        np.testing.assert_array_equal(graph.get_output(0).numpy()[0], weight[:, i])
