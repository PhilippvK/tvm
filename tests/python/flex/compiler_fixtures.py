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

"""Host-only compiler studies. Durations are synthetic and never measured."""


import numpy as np
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc

from dispatch_fixtures import CPU, EXACT, PROOF, dense_graph, find


def extract(mod=None, target=CPU, **kwargs):
    options = dict(numerical=EXACT, toolchain="host-test-v1", protocol="two-repeats-v1")
    return fc.extract(dense_graph() if mod is None else mod, target, **{**options, **kwargs})


def get_task(ex, variant_id, index=0):
    return find(ex.study.tasks, find(ex.study.variants, variant_id).steps[index].task)


def one_dense(m=3, n=4, k=8, *, dynamic=False):
    x = relay.var("x", shape=(m, k), dtype="int8")
    w = (
        relay.var("w", shape=(n, k), dtype="int8")
        if dynamic
        else relay.const(np.arange(n * k, dtype="int8").reshape(n, k))
    )
    return tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32"))


def pair_dense(same_weight=False):
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = np.arange(32, dtype="int8").reshape(4, 8)
    left = relay.nn.dense(x, relay.const(w), out_dtype="int32")
    right = relay.nn.dense(x, relay.const(w if same_weight else w + 1), out_dtype="int32")
    return tvm.IRModule.from_expr(relay.Tuple([left, right, left]))


def native(db, ex, task, cost, *, target=None, trace=None, args=None, unroll=False):
    from tvm import meta_schedule as ms

    native_task = ex.tasks[task.id]
    mod = native_task.dispatched[0]
    if trace is None:
        sch = tvm.tir.Schedule(mod)
        if unroll:
            block = sch.get_block("flex_dense")
            sch.unroll(sch.get_loops(block)[0])
        sch.enter_postproc()
        trace = sch.trace
    record = ms.database.TuningRecord(
        trace,
        db.commit_workload(mod),
        [cost * 1e-6] * 2,
        native_task.target if target is None else tvm.target.Target(target),
        ms.arg_info.ArgInfo.from_prim_func(mod["main"]) if args is None else args,
    )
    db.commit_tuning_record(record)
    return fc.observe(ex, task.id, record, correct=True, launch_ok=True)
