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
"""Check both Q31 intrinsics against integer double rounding."""
import numpy as np
import pytest
import tvm
from tvm import te, tir


@pytest.mark.parametrize("per_axis", [False, True])
@pytest.mark.parametrize("phase", [None, 0, 3], ids=["native", "early", "late"])
def test_double_rounding(per_axis, phase):
    cases = [(35713, 1831844131, -9), (-35713, 1831844131, -9)]
    for x in (-2147483648, -15, -3, -1, 0, 1, 3, 15, 2147483647):
        for m in (-2147483648, 0, 1 << 30, 2147483647):
            for shift in (-32, -31, -1, 0, 1):
                if -(1 << 31) <= x * (1 << max(shift, 0)) < (1 << 31):
                    cases.append((x, m, shift))
    shape = (len(cases),)
    x, m, s = [te.placeholder(shape, dtype="int32", name=name) for name in ("x", "m", "s")]

    def compute(i):
        if per_axis:
            return tir.q_multiply_shift_per_axis(
                x[i], m[i], tir.max(s[i], 0), tir.max(-s[i], 0), 31, True, True
            )
        return tir.q_multiply_shift(x[i], m[i], 31, s[i])

    y = te.compute(shape, compute)
    config = (
        {"tir.tflite_double_rounding": True}
        if phase is None
        else {"tir.add_lower_pass": [(phase, tir.transform.TFLiteDoubleRounding())]}
    )
    with tvm.transform.PassContext(config=config):
        fn = tvm.build(te.create_schedule(y.op), [x, m, s, y], target="llvm")
    result = tvm.nd.empty(shape, dtype="int32")
    fn(*(tvm.nd.array(col.copy()) for col in np.array(cases, dtype="int32").T), result)
    expected = []
    for value, multiplier, shift in cases:
        high = min(((value << max(shift, 0)) * multiplier + 2**30) // 2**31, 2**31 - 1)
        divisor = 1 << max(-shift, 0)
        magnitude = (abs(high) + divisor // 2) // divisor
        expected.append(0 if shift < -31 else (-magnitude if high < 0 else magnitude))
    np.testing.assert_array_equal(result.numpy(), expected)


def test_double_rounding_preserves_non_q31():
    """The TFLite policy must leave other fractional widths untouched."""
    x = te.placeholder((4,), dtype="int32")
    y = te.compute(x.shape, lambda i: tir.q_multiply_shift(x[i], 10001, 15, -1))
    original = tvm.IRModule({"main": te.create_prim_func([x, y])})
    transformed = tir.transform.TFLiteDoubleRounding()(original)
    tvm.ir.assert_structural_equal(original, transformed)
