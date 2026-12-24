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

"""Untimed checks of the exact native invocation and its guard allocations."""

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.relay.backend import Executor

from tvm.flex.dispatch.measurement import native
from tvm.flex.dispatch.validation import Case


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    path = tmp_path_factory.mktemp("bridge") / "bridge.so"
    native.compile_bridge(path)
    return native.Bridge(path)


def test_native_loop_checks_each_accumulator_without_clock(bridge):
    a = np.arange(4, dtype="int8")
    b = np.arange(16, dtype="int8").reshape(4, 4) - 7
    init = np.arange(4, dtype="int32") - 17
    expected = init + b.astype("int32") @ a.astype("int32")
    case = Case((a, b), (expected,))
    batch = native.Batch(case, 8, initial=init)
    assert len({g[-1].view.ctypes.data for g in batch.buffers}) == 8
    for row in batch.buffers:
        assert all(g.view.ctypes.data % 64 == 0 for g in row)
    calls = []

    def update(x, w, out):
        calls.append(True)
        out.copyfrom(out.numpy() + w.numpy().astype("int32") @ x.numpy().astype("int32"))

    runner = bridge.bind(tvm.runtime.convert(update), batch)
    runner.check(8)
    assert len(calls) == 8
    runner.check(1)
    assert len(calls) == 9
    batch.buffers[-1][-1].view[0] += 1
    with pytest.raises(ValueError, match="output"):
        batch.verify(8)
    with pytest.raises(ValueError, match="length"):
        runner.check(9)


def test_guard_and_immutable_inputs():
    x = np.arange(4, dtype="int32")
    batch = native.Batch(Case((x,), (x,)), 1)
    batch.prepare(1)
    with pytest.raises(ValueError, match="output"):
        batch.verify(1)
    data, out = batch.buffers[0]
    out.view[:] = x
    data.view[2] += 1
    with pytest.raises(ValueError, match="input"):
        batch.verify(1)
    data.view[:] = x
    out.storage[-1] ^= 1
    with pytest.raises(ValueError, match="guard"):
        batch.verify(1)


def test_launch_failure_is_not_a_sample(bridge):
    def error(*args):
        raise ValueError("deliberate")

    case = Case((), (np.arange(4, dtype="int32"),))
    call = bridge.bind(tvm.runtime.convert(error), native.Batch(case, 1))
    with pytest.raises(ValueError, match="launch"):
        call.check(1)


@pytest.mark.parametrize("backend", ["c", "llvm"])
def test_graph_aliases_one_producer_and_checks_all_outputs(bridge, tmp_path, backend):
    x = relay.var("x", shape=(3, 4), dtype="int32")
    a = relay.add(x, x)
    mod = tvm.IRModule.from_expr(relay.Tuple([a, relay.negative(a), a]))
    with tvm.transform.PassContext(opt_level=0, config={"tir.disable_vectorize": True}):
        f = relay.build(mod, target=backend, executor=Executor("graph"))
    path = tmp_path / "graph.so"
    f.export_library(str(path), cc="gcc", options=["-O3"])
    data = np.arange(12, dtype="int32").reshape(3, 4) - 4
    case = Case((data,), (data * 2, data * -2, data * 2))
    call = native.graph(bridge, path, case, ("x",), f.get_graph_json())
    call.check(1)
    assert len(call.batch.outputs) == 2
    assert call.batch.aliases == (0, 1, 0)
    with pytest.raises(ValueError, match="alias"):
        native.graph(
            bridge, path, Case((data,), (data * 2, data * -2, data)), ("x",), f.get_graph_json()
        )
