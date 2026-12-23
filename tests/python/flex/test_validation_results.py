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

"""The correctness oracle checks guarded buffers and does not infer integer accuracy."""

import numpy as np
import pytest
from tvm.flex.dispatch import validation as v


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("output", "output_mismatch"),
        ("guard", "guard_modified"),
        ("input", "input_modified"),
        ("nan", "nonfinite"),
        ("none", None),
    ],
)
def test_guarded_output_and_input(fault, reason):
    data = np.arange(4, dtype="float32")
    case = v.Case((data,), (data + 1,))

    def invoke(x, out):
        out[:] = x + 1
        if fault == "input":
            x[1] += 1
        if fault == "guard":
            import ctypes

            ctypes.c_uint8.from_address(out.ctypes.data + out.nbytes).value = 0
        if fault == "output":
            out[2] += 1
        if fault == "nan":
            out[1] = float("nan")

    check = v.check(case, invoke)
    assert check.reason == reason and check.ok == (reason is None)
    np.testing.assert_array_equal(case.inputs[0], data)


def test_tolerance_is_float_only_and_shapes_are_exact():
    for dtype, accepted in [("float32", True), ("int32", False)]:
        x = np.array([1000000], dtype=dtype)

        def invoke(a, b):
            b[:] = a + 1

        result = v.check(v.Case((x,), (x,)), invoke, protocol=v.Protocol(rtol=1e-5))
        assert result.ok == accepted
    with pytest.raises(ValueError, match="finite"):
        v.Case((np.array([np.inf], dtype="float32"),), (x,))
