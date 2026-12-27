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
@pytest.mark.parametrize("vectorize", [False, True])
def test_double_rounding(per_axis, phase, vectorize):
    cases = [(35713, 1831844131, -9), (-35713, 1831844131, -9)]
    for x in (-2147483648, -15, -3, -1, 0, 1, 3, 15, 2147483647):
        for m in (-2147483648, 0, 1 << 30, 2147483647):
            for shift in (-32, -31, -1, 0, 1):
                if -(1 << 31) <= x * (1 << max(shift, 0)) < (1 << 31):
                    cases.append((x, m, shift))
    cases.extend(cases[: -len(cases) % 4])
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
    schedule = te.create_schedule(y.op)
    if vectorize:
        _, inner = schedule[y].split(y.op.axis[0], factor=4)
        schedule[y].vectorize(inner)
    with tvm.transform.PassContext(config=config):
        fn = tvm.build(schedule, [x, m, s, y], target="llvm")
    result = tvm.nd.empty(shape, dtype="int32")
    fn(*(tvm.nd.array(col.copy()) for col in np.array(cases, dtype="int32").T), result)
    expected = []
    for value, multiplier, shift in cases:
        high = min(((value << max(shift, 0)) * multiplier + 2**30) // 2**31, 2**31 - 1)
        divisor = 1 << max(-shift, 0)
        magnitude = (abs(high) + divisor // 2) // divisor
        expected.append(0 if shift < -31 else (-magnitude if high < 0 else magnitude))
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("per_axis", [False, True])
def test_shift_negative_signed_input(per_axis):
    """Signed C left shift is undefined on negative inputs, even for zero bits."""
    x = te.placeholder((4,), dtype="int32")
    shift = te.placeholder((4,), dtype="int32")

    def multiply(i):
        if per_axis:
            return tir.q_multiply_shift_per_axis(x[i], 1 << 30, shift[i], 0, 31, True, False)
        return tir.q_multiply_shift(x[i], 1 << 30, 31, shift[i])

    y = te.compute((4,), multiply)
    mod = tvm.IRModule({"main": te.create_prim_func([x, shift, y])})
    lowered = tir.transform.TFLiteDoubleRounding()(mod)
    left = []

    def visit(node):
        if isinstance(node, tir.Call) and node.op.same_as(tvm.ir.Op.get("tir.shift_left")):
            left.append(node.args[0])

    tir.stmt_functor.post_order_visit(lowered["main"].body, visit)
    assert left and all(
        a.dtype == "int64" and tvm.tir.analysis.expr_deep_equal(a, tir.const(1, "int64"))
        for a in left
    )


def test_double_rounding_preserves_non_q31():
    """The TFLite policy must leave other fractional widths untouched."""
    x = te.placeholder((4,), dtype="int32")
    y = te.compute(x.shape, lambda i: tir.q_multiply_shift(x[i], 10001, 15, -1))
    original = tvm.IRModule({"main": te.create_prim_func([x, y])})
    transformed = tir.transform.TFLiteDoubleRounding()(original)
    tvm.ir.assert_structural_equal(original, transformed)


def test_rounding_after_cse():
    """Unrolling and algebraic passes should see compact Q31 intrinsics."""
    passes = []

    @tvm.instrument.pass_instrument
    class RecordPasses:
        def run_after_pass(self, mod, info):
            passes.append(info.name)

    x = te.placeholder((8,), dtype="int32")
    y = te.compute((8,), lambda i: tir.q_multiply_shift(x[i], 1831844131, 31, -9))
    schedule = te.create_schedule(y.op)
    schedule[y].unroll(y.op.axis[0])
    with tvm.transform.PassContext(
        config={"tir.tflite_double_rounding": True}, instruments=[RecordPasses()]
    ):
        tvm.lower(schedule, [x, y])
    assert passes.index("tir.CommonSubexprElimTIR") < passes.index("TFLiteDoubleRounding")


@pytest.mark.parametrize("target", ["llvm", "c"])
@pytest.mark.parametrize("constant", [False, True])
def test_nested_rounding(tmp_path, target, constant):
    """Late expansion handles nested Q31 calls with both constant and runtime inputs."""
    x = te.placeholder((4,), dtype="int32")
    data = np.array([35713, -35713, 0, 35713], dtype="int32")

    def compute(i):
        value = tir.const(35713, "int32") if constant else x[i]
        high = tir.q_multiply_shift(value, 1831844131, 31, -9)
        return tir.q_multiply_shift(high, 3 << 29, 31, -1)

    y = te.compute((4,), compute)
    schedule = te.create_schedule(y.op)
    schedule[y].unroll(y.op.axis[0])
    with tvm.transform.PassContext(config={"tir.tflite_double_rounding": True}):
        module = tvm.build(schedule, [x, y], target=target, name="nested")
    if target == "c":
        library = str(tmp_path / "nested.so")
        module.export_library(library, cc="cc")
        module = tvm.runtime.load_module(library)
    result = tvm.nd.empty((4,), dtype="int32")
    module["nested"](tvm.nd.array(data), result)
    np.testing.assert_array_equal(result.numpy(), [23] * 4 if constant else [23, -23, 0, 23])
