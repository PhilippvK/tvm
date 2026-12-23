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

"""Replay actual microkernel traces and check both the generated code and outputs."""

import json
import tarfile

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor
from tvm.flex.intrin.artifact import artifact
from tvm.relay.backend import Executor, Runtime

from compiler_fixtures import CPU, extract, fc, get_task, native, one_dense, pair_dense


def record_kernel(db, ex, key, cost=2):
    task = get_task(ex, key)
    trace = fc.kernel_trace(ex, task.id)
    assert [str(i.kind.name) for i in trace.insts].count("Tensorize") == 1
    return native(db, ex, task, cost, trace=trace)


@pytest.mark.parametrize("kind", ["c", "llvm"])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_kernel_imports_and_values(kind, reverse, tmp_path):
    ex = extract(pair_dense(), target=CPU.replace("llvm", kind))
    db = ms.database.MemoryDatabase()
    keys = ("i8_dot4", "i8_multi4")
    if reverse:
        keys = keys[::-1]
    obs = [record_kernel(db, ex, f"call{i}." + key) for i, key in enumerate(keys)]
    plan = fc.select(ex, obs, database=db)
    assert not plan.errors and len(plan.scheduled) == 2
    assert [plan.result.tasks_for(f"call{i}")[0].kernel.id for i in (0, 1)] == list(keys)
    factory = fc.build(ex, plan, database=db)
    graph = json.loads(factory.get_graph_json())
    for i, key in enumerate(keys):
        fn = graph["nodes"][graph["heads"][i][0]]["attrs"]["func_name"]
        prim = next(iter(factory.function_metadata[fn].tir_primfuncs.values()))
        expected = artifact(ex.assessment.resolution, key)
        assert expected.symbol in prim.script()
        assert "pragma_import_" + kind in prim.script()
        if kind == "c":
            assert expected.source.strip() in factory.get_lib().get_source()
    if kind == "c":
        path = str(tmp_path / "mixed.so")
        factory.export_library(path, cc="gcc")
        factory = tvm.runtime.load_module(path)
    graph = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    x = np.arange(24, dtype="int8").reshape(3, 8) - 13
    graph.run(x=x)
    w = np.arange(32, dtype="int32").reshape(4, 8)
    for i in range(3):
        np.testing.assert_array_equal(
            graph.get_output(i).numpy(), x.astype("int32") @ (w + (i % 2)).T
        )


def test_wrong_tensorize_implementation_and_dynamic_single_lane():
    ex = extract(one_dense())
    db = ms.database.MemoryDatabase()
    single = get_task(ex, "call0.i8_dot4")
    multi = get_task(ex, "call0.i8_multi4")
    wrong = native(db, ex, multi, 0.1, trace=fc.kernel_trace(ex, single.id))
    assert "kernel" in str(fc.select(ex, [wrong], database=db).errors[wrong.id])
    with pytest.raises(ValueError, match="kernel"):
        fc.kernel_trace(ex, get_task(ex, "call0.scalar").id)
    ex = extract(one_dense(dynamic=True))
    obs = record_kernel(db, ex, "call0.i8_dot4")
    plan = fc.select(ex, [obs], database=db)
    factory = fc.build(ex, plan, database=db)
    graph = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    x = np.arange(24, dtype="int8").reshape(3, 8)
    w = np.arange(32, dtype="int8").reshape(4, 8)
    graph.run(x=x, w=w)
    np.testing.assert_array_equal(graph.get_output(0).numpy(), x.astype("int32") @ w.T)


def test_replayed_crt_archive(tmp_path):
    target = "c -device=flex_cpu -profile=portable_crt -intrinsics=portable_multi_dotp"
    ex = extract(
        one_dense(),
        target=target,
        runtime=Runtime("crt", {"system-lib": True}),
        executor=Executor("aot"),
    )
    db = ms.database.MemoryDatabase()
    obs = record_kernel(db, ex, "call0.i8_multi4")
    factory = fc.build(ex, fc.select(ex, [obs], database=db), database=db)
    path = tmp_path / "replay.tar"
    tvm.micro.export_model_library_format(factory, path)
    with tarfile.open(path) as archive:
        code = b"".join(
            archive.extractfile(f).read()
            for f in archive.getmembers()
            if f.name.startswith("./codegen/host/") and f.name.endswith(".c")
        )
        assert b"flex_uk_" in code and b"tvmgen_default" in code
        assert b"TVMBackendParallelLaunch" not in code
