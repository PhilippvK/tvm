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

"""Private patch storage, graph switch costs and runtime checks on unpinned CPUs."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms, tir
from tvm.contrib import graph_executor
from tvm.flex import dispatch as d

from compiler_fixtures import extract, fc, get_task, native
from spatial_fixtures import HOST, sample


def request(kind="llvm", threads=2, workers=2, budget=256, resources=None):
    mod, feed, ref = sample(zero=-5)
    mod = tvm.IRModule.from_expr(relay.nn.relu(mod["main"].body))
    candidate = fc.Implementation(
        im2col=fc.Im2Col("local", 4, k_block=16, n_block=3, workers=workers)
    )
    ex = extract(
        mod,
        target=HOST.replace("llvm", kind) + f" -num-cores={threads}",
        per_call={"call0": (candidate,)},
        resources=resources or d.Resources("cpp", threads, budget),
    )
    return ex, feed, np.maximum(ref, 0)


def records(ex):
    db = ms.database.MemoryDatabase()
    parallel = get_task(ex, "graph.option1")
    rows = [
        native(db, ex, get_task(ex, "graph.base"), 9),
        native(db, ex, get_task(ex, "graph.base", 1), 2),
        native(db, ex, parallel, 1, trace=fc.im2col_trace(ex, parallel.id)),
    ]
    return db, rows


def test_workers_scope_scratch_and_transitions():
    ex, _, ref = request()
    task = get_task(ex, "graph.option1")
    assert task.execution.threads == 2 and task.private_bytes == 128
    assert task.schedule == "parallel"
    from tvm.flex.dispatch.compiler.spatial import patch_schedule

    mod = tvm.lower(patch_schedule(ex, task).mod)
    loops = []
    allocations = []

    def visit(node):
        if isinstance(node, tir.For) and node.kind == tir.ForKind.PARALLEL:
            loops.append(node)
        if isinstance(node, tir.Allocate):
            allocations.append(node)

    tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    assert len(loops) == len(allocations) == 1
    assert list(map(int, allocations[0].extents)) == [128]
    allocations.clear()
    tir.stmt_functor.post_order_visit(loops[0].body, visit)
    assert len(allocations) == 1
    db, rows = records(ex)
    for charge in (None, 10):
        slow = fc.select_graph(ex, rows, database=db, switch_us=charge)
        assert slow.total_us == 11 and not slow.charges
    key = "all/2/*->all/1/*"
    plan = fc.select_graph(ex, rows, database=db, switch_us={key: 3})
    assert plan.calls["call0"].spatial.execution.threads == 2
    assert plan.total_us == 6 and plan.charges == {"call1:" + key: 3}
    assert plan.peak_bytes == max(2 * ref.nbytes, ref.nbytes + 256)
    small, _, _ = request(budget=255)
    db, rows = records(small)
    assert fc.select_graph(small, rows, database=db, switch_us=3).total_us == 11


def test_invalid_worker_options_and_stale_runtime(monkeypatch):
    for workers in (0, -1):
        with pytest.raises(ValueError, match="worker"):
            fc.Im2Col("local", 4, workers=workers)
    with pytest.raises(ValueError, match="local"):
        fc.Im2Col("global", workers=2)
    for kw in (
        dict(threads=1),
        dict(workers=3),
        dict(resources=d.Resources("cpp", 1, 1000)),
        dict(resources=d.Resources("cpp", 2, 1000, {"all": (0, 1)}, True)),
    ):
        with pytest.raises(ValueError, match="worker|pool"):
            request(**kw)
    ex, _, _ = request()
    db, rows = records(ex)
    plan = fc.select_graph(ex, rows, database=db, switch_us=1)
    monkeypatch.setattr(tvm, "get_global_func", lambda name: lambda: 4)
    with pytest.raises(ValueError, match="pool"):
        plan.check_runtime()


def actual(kind):
    ex, feed, ref = request(kind)
    db, rows = records(ex)
    chosen = fc.select_graph(ex, rows, database=db, switch_us=1)
    assert chosen.calls["call0"].spatial.im2col.workers == 2
    plan = fc.GraphSelection.from_json(chosen.to_json())
    factory = fc.build(ex, plan, database=db)
    lib = factory.get_lib()
    with tempfile.TemporaryDirectory() as tmp:
        if kind == "c":
            assert "TVMBackendParallelLaunch(" in lib.get_source()
            output = str(Path(tmp) / "worker.so")
            lib.export_library(output, cc="gcc", options=["-std=c11", "-O1"])
            lib = tvm.runtime.load_module(output)
        else:
            assert "TVMBackendParallelLaunch" in lib.get_source("ll")
        rt = graph_executor.create(factory.get_graph_json(), lib, tvm.cpu())
        rt.set_input(**factory.get_params())
        for _ in range(10):
            plan.check_runtime()
            rt.run(**feed)
            np.testing.assert_array_equal(rt.get_output(0).numpy(), ref)


def test_two_worker_compiled_launches():
    env = dict(os.environ, TVM_BIND_THREADS="0", TVM_NUM_THREADS="2", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", __file__], env=env, check=True, timeout=120)


def test_direct_quantized_temporaries_count_toward_live_workspace():
    ex, _, ref = request()
    db, rows = records(ex)
    direct = fc.select_graph(ex, rows, database=db)
    assert direct.calls["call0"].temporary_bytes > ref.nbytes
    assert direct.peak_bytes == direct.calls["call0"].temporary_bytes + ref.nbytes
    limit = 2 * ref.nbytes
    with pytest.raises(ValueError, match="workspace|switch"):
        fc.select_graph(ex, rows, database=db, workspace_bytes=limit)
    pooled = fc.select_graph(ex, rows, database=db, workspace_bytes=limit, switch_us=10)
    assert pooled.calls["call0"].temporary_bytes == 2 * 128
    assert pooled.peak_bytes == limit and pooled.total_us == 13


if __name__ == "__main__":
    actual("llvm")
    actual("c")
