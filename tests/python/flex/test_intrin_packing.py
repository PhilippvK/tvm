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

"""Offline NK weight tiling without padding, lossy casts or data-dependent sizing."""

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.intrin import builtin_catalog
from tvm.flex.intrin.packing import pack_weight, unpack_weight
from tvm.flex.target import assess
from tvm.flex.workload import describe


@pytest.mark.parametrize("entry", ["i8_dot4", "i8_multi4", "f32_dot4", "arm_dot2"])
def test_round_trip(entry):
    kernel = builtin_catalog().get(entry)
    op = kernel.instruction.op
    w = np.arange(2 * op.n * 3 * op.k, dtype=op.rhs).reshape(3 * op.k, 2 * op.n).T
    packed = pack_weight(w, kernel)
    assert packed.shape == (2, 3, op.n, op.k) and packed.flags.c_contiguous
    assert packed.nbytes == w.nbytes
    np.testing.assert_array_equal(packed[1, 2], w[op.n :, 2 * op.k :])
    np.testing.assert_array_equal(unpack_weight(packed, kernel), w)


def test_limited_storage_and_invalid_shapes():
    kernel = builtin_catalog().get("i8_multi4")
    w = np.ones((4, 8), "int8")
    with pytest.raises(ValueError, match="storage"):
        pack_weight(w, kernel, capacity=31)
    for data in (w[:, :7], w[:3], w[:0], w.astype("uint8"), w.reshape(1, 4, 8)):
        with pytest.raises(ValueError):
            pack_weight(data, kernel)
    with pytest.raises(ValueError):
        unpack_weight(w.reshape(1, 4, 2, 4), kernel)


def test_dequantized_pointwise_does_not_expand_storage():
    x = relay.var("x", shape=(1, 3, 2, 4), dtype="float32")
    w = relay.const(np.arange(16, dtype="int8").reshape(1, 1, 4, 4))
    weight = relay.qnn.op.dequantize(w, relay.const(0.125), relay.const(0))
    pointwise = relay.nn.conv2d(x, weight, data_layout="NHWC", kernel_layout="HWIO")
    report = describe(tvm.IRModule.from_expr(pointwise))
    result = assess("llvm -device=flex_cpu -profile=host_scalar -intrinsics=portable_dotp", report)
    layer = result.layers[-1]
    match = next(c for c in layer.candidates if c.kernel_id == "f32_dot4")
    assert layer.selected is None and match.packed_bytes == 64
    assert "storage" in [reason.code for reason in match.reasons]
