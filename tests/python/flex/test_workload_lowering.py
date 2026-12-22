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

"""Confirm that analysis preserves the graph consumed by native Relay lowering."""

import shutil

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import relay
from tvm.contrib import graph_executor
from tvm.flex.workload import describe


@tvm.testing.requires_llvm
@pytest.mark.parametrize("target", ["c", "llvm"])
@pytest.mark.parametrize("dtype", ["float32", "int8"])
def test_dense_host_lowering(tmp_path, target, dtype):
    if target == "c" and not shutil.which("gcc"):
        pytest.skip("A host C compiler is required to link generated C")
    x = relay.var("x", shape=(2, 4), dtype=dtype)
    w = relay.var("w", shape=(3, 4), dtype=dtype)
    data = np.arange(-4, 4, dtype=dtype).reshape(2, 4)
    params = {"w": np.arange(-6, 6, dtype=dtype).reshape(3, 4)}
    if dtype == "int8":
        scale, zero = relay.const(0.25), relay.const(0)
        expr = relay.qnn.op.dense(x, w, zero, zero, scale, scale, units=3)
        expected = data.astype("int32") @ params["w"].T
    else:
        expr = relay.nn.dense(x, w)
        expected = data @ params["w"].T
    mod = tvm.IRModule.from_expr(expr)
    before = mod.astext()
    report = describe(mod, params)
    assert mod.astext() == before and len(mod["main"].params) == 2
    assert report.occurrences[0].weight.analysis.raw_bytes == params["w"].nbytes
    config = {"tir.disable_vectorize": True} if target == "c" else {}
    with tvm.transform.PassContext(opt_level=3, config=config):
        factory = relay.build(mod, target=target, params=params)
    assert factory.get_lib().type_key == target
    path = str(tmp_path / "graph.so")
    factory.export_library(path, **({"cc": "gcc"} if target == "c" else {}))
    module = graph_executor.GraphModule(tvm.runtime.load_module(path)["default"](tvm.cpu(0)))
    module.run(x=data)
    result = module.get_output(0).numpy()
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)
