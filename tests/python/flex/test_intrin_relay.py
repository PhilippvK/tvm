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

"""An internal two-input contraction with explicit kernel and packed layout identity."""

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.contrib import graph_executor
from tvm.flex.target import resolve

HOST = "-device=flex_cpu -profile=host_scalar -intrinsics=portable_multi_dotp,portable_dotp"


def test_internal_op():
    target = tvm.target.Target("llvm " + HOST)
    state = resolve(target)
    entry = state.profile.catalog.get("i8_multi4")
    op = tvm.ir.Op.get("nn.flex_packed_dense")
    strategy = op.get_attr("FTVMStrategy")
    assert strategy.has_specialization("flex_cpu")
    assert not strategy.has_specialization("arm_cpu")
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = relay.var("w", shape=(2, 2, 4, 4), dtype="int8")
    attrs = tvm.ir.make_node(
        "relay.attrs.FlexPackedDenseAttrs",
        kernel_id=entry.id,
        kernel_digest=entry.digest,
        runtime_mode="cpp",
    )
    call = relay.Call(op, [x, w], attrs)
    mod = relay.transform.InferType()(tvm.IRModule.from_expr(call))
    assert tuple(mod["main"].body.checked_type.shape) == (3, 8)
    assert mod["main"].body.checked_type.dtype == "int32"
    assert mod["main"].body.attrs.kernel_digest == entry.digest
    loaded = tvm.ir.load_json(tvm.ir.save_json(mod))
    tvm.ir.assert_structural_equal(mod, loaded)

    # Replaying the same IR against a catalog without this definition must fail closed.
    with pytest.raises((ValueError, tvm.error.TVMError), match="(catalog|kernel|unknown)"):
        relay.build(loaded, target="llvm -device=flex_cpu -profile=host_scalar")
    built = relay.build(loaded, target=target)
    graph = graph_executor.GraphModule(built["default"](tvm.cpu(0)))
    a = np.arange(24, dtype="int8").reshape(3, 8)
    b = np.arange(64, dtype="int8").reshape(8, 8)
    packed = b.reshape(2, 4, 2, 4).transpose(0, 2, 1, 3).copy()
    graph.run(x=a, w=packed)
    np.testing.assert_array_equal(graph.get_output(0).numpy(), a.astype("int32") @ b.T)
