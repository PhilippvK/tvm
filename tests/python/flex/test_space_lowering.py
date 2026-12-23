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

"""Generated imports, runtime parameters and deployment artifacts."""

import tarfile

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor
from tvm.flex.dispatch import space
from tvm.flex.intrin.artifact import artifact
from tvm.flex.intrin.tensorize import register, tensorized_tile
from tvm.relay.backend import Executor, Runtime

from compiler_fixtures import CPU, extract, fc, get_task, one_dense
from space_fixtures import choose, observation


def test_generated_crt_aot_has_one_import_and_no_runtime_parallelism(tmp_path):
    target = "c -device=flex_cpu -profile=portable_crt -intrinsics=portable_multi_dotp"
    study = space.create(
        extract(
            one_dense(),
            target=target,
            runtime=Runtime("crt", {"system-lib": True}),
            executor=Executor("aot"),
        ),
        space.Config(rules=("tiled",), row_tiles=(3,), unroll=(3,), orders=("mn",)),
        seed=14,
    )
    ex = study.extraction
    task = get_task(ex, "call0.i8_multi4")
    candidate = next(
        c
        for c in study.for_task(task.id).generate().candidates
        if any(i.kind.name == "Unroll" for i in c.trace.insts)
    )
    db = ms.database.MemoryDatabase()
    obs = observation(db, study, candidate, 5)
    plan = fc.select(ex, [obs], database=db)
    assert not plan.errors
    factory = fc.build(ex, plan, database=db)
    path = tmp_path / "generated.tar"
    tvm.micro.export_model_library_format(factory, path)
    with tarfile.open(path) as archive:
        code = b"".join(
            archive.extractfile(f).read()
            for f in archive.getmembers()
            if f.name.startswith("./codegen/host/") and f.name.endswith(".c")
        )
    bound = artifact(ex.assessment.resolution, task.kernel.id)
    assert code.count(bound.payload.encode()) == 1
    assert code.count(bound.symbol.encode()) >= 2
    assert b"TVMBackendParallelLaunch" not in code


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_standalone_import_and_fused_call_have_separate_registry_names(kind, tmp_path):
    base = extract(one_dense(), target=CPU.replace("llvm", kind))
    state = base.assessment.resolution
    embedded = register(state, "i8_dot4")
    outer = register(state, "i8_dot4", embed_import=False)
    assert embedded.artifact == outer.artifact and embedded.name != outer.name
    module = tvm.build(tensorized_tile(outer), target=base.target)
    if kind == "c":
        assert module.get_source().count(outer.artifact.payload) == 1
        path = str(tmp_path / "update.so")
        module.export_library(path, cc="gcc")
        module = tvm.runtime.load_module(path)
    x = tvm.nd.array(np.array([1, -3, 7, -4], dtype="int8"))
    y = tvm.nd.array(np.array([[2, 3, 4, 5]], dtype="int8"))
    acc = tvm.nd.array(np.array([17], dtype="int32"))
    module["flex_tile"](x, y, acc)
    np.testing.assert_array_equal(acc.numpy(), [18])


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_dynamic_kernel_observes_each_runtime_weight(kind, tmp_path):
    study = space.create(
        extract(one_dense(dynamic=True), target=CPU.replace("llvm", kind)), seed=27
    )
    ex = study.extraction
    task = get_task(ex, "call0.i8_dot4")
    assert not task.bindings[0].weight
    candidate = choose(study.for_task(task.id), task.id)
    db = ms.database.MemoryDatabase()
    obs = observation(db, study, candidate, 5)
    plan = fc.select(ex, [obs], database=db)
    assert not plan.errors
    factory = fc.build(ex, plan, database=db)
    if kind == "c":
        path = str(tmp_path / "dynamic.so")
        factory.export_library(path, cc="gcc")
        factory = tvm.runtime.load_module(path)
    rt = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    data = np.arange(24, dtype="int8").reshape(3, 8) - 13
    for offset in (-17, 42):
        w = np.arange(32, dtype="int8").reshape(4, 8) + offset
        rt.run(x=data, w=w)
        np.testing.assert_array_equal(rt.get_output(0).numpy(), data.astype("int32") @ w.T)


@pytest.mark.parametrize("leading", [(), (2,)])
@pytest.mark.parametrize("order", ["mn", "nm"])
def test_split_rows_are_adjacent_and_preserve_batch_axes(order, leading):
    from tvm import relay

    shape = leading + (12, 8)
    x = relay.var("x", shape=shape, dtype="int8")
    weights = np.arange(40, dtype="int8").reshape(5, 8)
    mod = tvm.IRModule.from_expr(relay.nn.dense(x, relay.const(weights), out_dtype="int32"))
    config = space.Config(rules=("tiled",), orders=(order,), row_tiles=(3,), unroll=(3,))
    study = space.create(extract(mod), config, seed=8)
    ex = study.extraction
    task = get_task(ex, "call0.scalar")
    context = study.for_task(task.id)
    schedules = context.context.generate_design_space()
    assert len(schedules) == 2
    for sch in schedules:
        loops = sch.get_loops(sch.get_block("flex_dense"))
        actual = tuple(int(sch.get(loop).extent) for loop in loops)
        assert actual == leading + ((4, 3, 5, 8) if order == "mn" else (5, 4, 3, 8))
    candidate = choose(context, task.id)
    db = ms.database.MemoryDatabase()
    obs = observation(db, study, candidate, 5)
    plan = fc.select(ex, [obs], database=db)
    assert not plan.errors
    factory = fc.build(ex, plan, database=db)
    graph = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    data = np.arange(np.prod(shape), dtype="int8").reshape(shape)
    graph.run(x=data)
    np.testing.assert_array_equal(graph.get_output(0).numpy(), data.astype("int32") @ weights.T)
