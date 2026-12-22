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
"""Small TFLite FlatBuffers built without TensorFlow or model downloads."""

import numpy as np
import pytest

import tvm
import tvm.testing
from tvm.driver import tvmc
from tvm.target import codegen

flatbuffers = pytest.importorskip("flatbuffers")
tflite = pytest.importorskip("tflite")


def model_bytes(op, tensors, inputs, options, weights=None):
    """Emit one operator with optional quantization. The last tensor is the result."""
    b = flatbuffers.Builder(1024)

    def table(name, **fields):
        getattr(tflite, name + "Start")(b)
        for key, value in fields.items():
            getattr(tflite, name + "Add" + key)(b, value)
        return getattr(tflite, name + "End")(b)

    def offsets(vector, entries):
        getattr(tflite, vector + "Vector")(b, len(entries))
        for entry in reversed(entries):
            b.PrependUOffsetTRelative(entry)
        return b.EndVector()

    def ints(values):
        return b.CreateNumpyVector(np.asarray(values, dtype="int32"))

    def tensor(name, shape, scale, zero_point, dtype="INT8"):
        quantization = 0
        if scale is not None:
            quantization = table(
                "QuantizationParameters",
                Scale=b.CreateNumpyVector(np.array([scale], dtype="float32")),
                ZeroPoint=b.CreateNumpyVector(np.array([zero_point], dtype="int64")),
            )
        return table(
            "Tensor",
            Shape=ints(shape),
            Type=getattr(tflite.TensorType, dtype),
            Buffer=int(name == "weight"),
            Name=b.CreateString(name),
            Quantization=quantization,
        )

    option_name, fields = options
    op_inputs = [0, 1, -1] if weights is not None else inputs
    operator = table(
        "Operator",
        Inputs=ints(op_inputs),
        Outputs=ints([len(tensors) - 1]),
        BuiltinOptionsType=getattr(tflite.BuiltinOptions, option_name),
        BuiltinOptions=table(option_name, **fields),
    )
    graph = table(
        "SubGraph",
        Tensors=offsets("SubGraphStartTensors", [tensor(*spec) for spec in tensors]),
        Inputs=ints(inputs),
        Outputs=ints([len(tensors) - 1]),
        Operators=offsets("SubGraphStartOperators", [operator]),
        Name=b.CreateString("main"),
    )
    code = getattr(tflite.BuiltinOperator, op)
    opcode = table(
        "OperatorCode",
        BuiltinCode=code,
        DeprecatedBuiltinCode=code,
        Version=4 if weights is not None else 2,
    )
    buffers = [table("Buffer")]
    if weights is not None:
        buffers.append(table("Buffer", Data=b.CreateByteVector(weights.tobytes())))
    model = table(
        "Model",
        Version=3,
        OperatorCodes=offsets("ModelStartOperatorCodes", [opcode]),
        Subgraphs=offsets("ModelStartSubgraphs", [graph]),
        Buffers=offsets("ModelStartBuffers", buffers),
    )
    b.Finish(model, file_identifier=b"TFL3")
    return bytes(b.Output())


def compile_run(tmp_path, model, inputs, enabled, target="llvm"):
    package = tvmc.compile(
        model,
        target=target,
        tflite_double_rounding=enabled,
        package_path=str(tmp_path / "model.tar"),
    )
    return tvmc.run(package, device="cpu", inputs=inputs).outputs["output_0"]


@tvm.testing.requires_llvm
def test_sse_integer_requantization(tmp_path):
    host = tvm.target.Target("llvm -mcpu=" + codegen.llvm_get_system_cpu())
    if not codegen.target_has_features("sse4.1", host):
        pytest.skip("SSE4.1 host required for the float32 default path")
    data = np.array([1, -1, 4, -4, 127, -128], dtype="int8")[:, None]
    weights = np.array([1, -1, 127, -127], dtype="int8")[:, None]
    path = tmp_path / "fc.tflite"
    path.write_bytes(
        model_bytes(
            "FULLY_CONNECTED",
            [("x", data.shape, 0.75, 0), ("weight", weights.shape, 0.5, 0), ("y", (6, 4), 1, 0)],
            [0],
            ("FullyConnectedOptions", {}),
            weights,
        )
    )
    model = tvmc.load(str(path))
    dot = data.astype("int64") @ weights.T
    high = (3 * dot + 2) // 4
    double = np.sign(high) * ((np.abs(high) + 1) // 2)
    single = (3 * dot + 4) // 8
    for enabled in (False, True, False):
        actual = compile_run(tmp_path, model, {"x": data}, enabled, "llvm -mcpu=penryn")
        expected = double if enabled else single
        np.testing.assert_array_equal(actual, expected.clip(-128, 127).astype("int8"))


def q31(values, multiplier):
    """Integer reference with a remainder threshold for signed power-of-two division."""
    fraction, exponent = np.frexp(float(multiplier))
    significand = int(np.floor(fraction * (1 << 31) + 0.5))
    if significand == 1 << 31:
        significand >>= 1
        exponent += 1
    if exponent < -31:
        return np.zeros_like(values)
    product = (values << max(int(exponent), 0)) * significand
    high = np.minimum((product + (1 << 30)) >> 31, (1 << 31) - 1)
    bits = max(-int(exponent), 0)
    mask = (1 << bits) - 1
    threshold = (mask >> 1) + (high < 0)
    return (high >> bits) + ((high & mask) > threshold)


@tvm.testing.requires_llvm
@pytest.mark.parametrize("scales", [(0.125, 0.25, 0.5), (0.117, 0.059, 0.031)])
@pytest.mark.parametrize("relu", [False, True])
@pytest.mark.parametrize("target", ["llvm", "llvm -device=flex_cpu"])
def test_int8_residual(tmp_path, scales, relu, target):
    lhs = np.arange(-128, 128, dtype="int8").reshape(16, 16)
    rhs = np.arange(-120, 120, 15, dtype="int8")[None, :]
    a, b, out = map(float, np.array(scales, dtype="float32"))
    path = tmp_path / "add.tflite"
    activation = tflite.ActivationFunctionType.RELU if relu else 0
    path.write_bytes(
        model_bytes(
            "ADD",
            [("x", lhs.shape, a, -7), ("z", rhs.shape, b, 13), ("y", lhs.shape, out, -3)],
            [0, 1],
            ("AddOptions", {"FusedActivationFunction": activation}),
        )
    )
    model = tvmc.load(str(path), tflite_double_rounding=True)
    assert "qnn.add" not in str(model.mod)
    assert str(model.mod).count("qnn.requantize") == 3
    actual = compile_run(tmp_path, model, {"x": lhs, "z": rhs}, True, target)
    scale = 2 * max(a, b)
    left = q31((lhs.astype("int64") + 7) << 20, a / scale)
    right = q31((rhs.astype("int64") - 13) << 20, b / scale)
    expected = q31(left + right, scale / ((1 << 20) * out)) - 3
    np.testing.assert_array_equal(actual, expected.clip(-3 if relu else -128, 127).astype("int8"))
    assert "qnn.add" in str(tvmc.load(str(path)).mod)


def test_uint8_residual_unchanged(tmp_path):
    path = tmp_path / "unsigned.tflite"
    tensors = [(name, (2,), 0.5, 127, "UINT8") for name in ("lhs", "rhs", "out")]
    path.write_bytes(model_bytes("ADD", tensors, [0, 1], ("AddOptions", {})))
    model = tvmc.load(str(path), tflite_double_rounding=True)
    assert "qnn.add" in str(model.mod)


@tvm.testing.requires_llvm
def test_tvmc_import_policy(tmp_path):
    """The CLI must select ADD semantics before loading, even for an inferred frontend."""
    from tvm.driver.tvmc.main import _main

    path = tmp_path / "add.tflite"
    tensors = [("x", (2,), 0.25, 0), ("z", (2,), 0.25, 0), ("y", (2,), 1.0, 0)]
    path.write_bytes(model_bytes("ADD", tensors, [0, 1], ("AddOptions", {})))
    inputs = {name: np.array([-1, 1], dtype="int8") for name in ("x", "z")}
    output = str(tmp_path / "cli.tar")
    _main(["compile", "--target", "llvm", "--tflite-double-rounding", "-o", output, str(path)])
    result = tvmc.run(tvmc.TVMCPackage(output), device="cpu", inputs=inputs)
    np.testing.assert_array_equal(result.outputs["output_0"], [-1, 1])

    # The import policy also travels with the model in the Python driver.
    model = tvmc.load(str(path), tflite_double_rounding=True)
    package = tvmc.compile(model, target="llvm", package_path=str(tmp_path / "api.tar"))
    result = tvmc.run(package, device="cpu", inputs=inputs)
    np.testing.assert_array_equal(result.outputs["output_0"], [-1, 1])


def pool_model(shape, size, dtype="INT8", padding="VALID", relu=False):
    height, width = size
    zero = -3 if dtype == "INT8" else 123
    oh, ow = shape[1:3]
    if padding == "VALID":
        oh, ow = oh - height + 1, ow - width + 1
    output = (shape[0], oh, ow, shape[3])
    return model_bytes(
        "AVERAGE_POOL_2D",
        [("x", shape, 0.125, zero, dtype), ("y", output, 0.125, zero, dtype)],
        [0],
        (
            "Pool2DOptions",
            {
                "FilterHeight": height,
                "FilterWidth": width,
                "StrideH": 1,
                "StrideW": 1,
                "Padding": getattr(tflite.Padding, padding),
                "FusedActivationFunction": tflite.ActivationFunctionType.RELU if relu else 0,
            },
        ),
    )


@tvm.testing.requires_llvm
@pytest.mark.parametrize("height, width", [(1, 2), (1, 3), (2, 2), (1, 5)])
@pytest.mark.parametrize("relu", [False, True])
@pytest.mark.parametrize("target", ["llvm", "llvm -device=flex_cpu"])
def test_int8_global_average(tmp_path, height, width, relu, target):
    size = height * width
    data = np.zeros((2, height, width, 8), dtype="int8")
    # Include both signs of ties, values next to ties, saturation boundaries and zero.
    data[0, 0, 0] = [1, -1, 2, -2, 3, -3, 0, 7]
    data[1] = [-128, 127, 0, 4, -4, 8, -8, 63]
    path = tmp_path / "pool.tflite"
    path.write_bytes(pool_model(data.shape, (height, width), relu=relu))
    model = tvmc.load(str(path), tflite_double_rounding=True)
    total = data.astype("int64").sum(axis=(1, 2), keepdims=True)
    expected = np.sign(total) * ((np.abs(total) + size // 2) // size)
    actual = compile_run(tmp_path, model, {"x": data}, True, target)
    np.testing.assert_array_equal(actual, expected.clip(-3 if relu else -128, 127).astype("int8"))
    assert "nn.avg_pool2d" in str(tvmc.load(str(path)).mod)


@pytest.mark.parametrize(
    "size, dtype, padding",
    [((2, 2), "INT8", "VALID"), ((3, 3), "INT8", "SAME"), ((3, 3), "UINT8", "VALID")],
)
def test_other_average_pooling_unchanged(tmp_path, size, dtype, padding):
    path = tmp_path / "pool.tflite"
    path.write_bytes(pool_model((1, 3, 3, 1), size, dtype, padding))
    default = tvmc.load(str(path)).mod
    enabled = tvmc.load(str(path), tflite_double_rounding=True).mod
    tvm.ir.assert_structural_equal(default["main"], enabled["main"])
    assert "nn.avg_pool2d" in str(enabled)


def test_large_global_average_widens_before_sum(tmp_path):
    """The negative extreme and the rounding bias must both fit the accumulator."""
    path = tmp_path / "large.tflite"
    path.write_bytes(pool_model((1, 4096, 4096, 1), (4096, 4096)))
    model = tvmc.load(str(path), tflite_double_rounding=True)
    typed = tvm.relay.transform.InferType()(model.mod)
    reductions = []

    def observe(node):
        if isinstance(node, tvm.relay.Call) and node.op == tvm.ir.Op.get("sum"):
            reductions.append(node.checked_type.dtype)

    tvm.relay.analysis.post_order_visit(typed["main"].body, observe)
    assert reductions == ["int64"]
    from tvm.driver import flex

    flex.assess(model, target="llvm -device=flex_cpu").require_scalar()


@tvm.testing.requires_llvm
@pytest.mark.parametrize("dtype", ["FLOAT32", "INT8"])
@pytest.mark.parametrize("target", ["llvm", "llvm -device=flex_cpu"])
def test_workload_add(tmp_path, dtype, target):
    from tvm.flex.workload import describe

    quantized = dtype == "INT8"
    scale = 0.25 if quantized else None
    tensors = [(name, (1, 4), scale, 0, dtype) for name in ("x", "z", "y")]
    path = tmp_path / "add.tflite"
    path.write_bytes(model_bytes("ADD", tensors, [0, 1], ("AddOptions", {})))
    model = tvmc.load(str(path))
    report = describe(model.mod, model.params, source_format="tflite")
    x, z = [tvm.relay.var(name, shape=(1, 4), dtype=dtype.lower()) for name in ("a", "b")]
    if quantized:
        s, zp = tvm.relay.const(scale), tvm.relay.const(0)
        ref = tvm.relay.qnn.op.add(x, z, s, zp, s, zp, s, zp)
    else:
        ref = x + z
    assert report.workloads == describe(tvm.IRModule.from_expr(ref)).workloads
    a = np.array([[-127, -5, 2, 127]], dtype.lower())
    b = np.array([[-16, 4, 0, 9]], dtype.lower())
    expected = (a.astype("int32") + b).clip(-128, 127).astype("int8") if quantized else a + b
    actual = compile_run(tmp_path, model, {"x": a, "z": b}, False, target)
    np.testing.assert_array_equal(actual, expected)
    if quantized:
        enabled = tvmc.load(str(path), tflite_double_rounding=True)
        other = describe(enabled.mod, enabled.params)
        assert other.tflite_double_rounding and not other.warnings
        assert other.workloads != report.workloads
        assert [c.operator for c in other.occurrences].count("qnn.requantize") == 3
        assert not report.tflite_double_rounding


@tvm.testing.requires_llvm
@pytest.mark.parametrize("target", ["llvm", "llvm -device=flex_cpu"])
def test_workload_int8_fully_connected(tmp_path, target):
    from tvm.flex.workload import describe

    data = np.array([[1, 2, -3], [-4, 1, 0]], "int8")
    weights = np.array([[0, -1, 1], [1, 1, -8]], "int8")
    path = tmp_path / "fc.tflite"
    path.write_bytes(
        model_bytes(
            "FULLY_CONNECTED",
            [("x", data.shape, 0.5, 0), ("weight", weights.shape, 0.5, 0), ("y", (2, 2), 0.25, 0)],
            [0],
            ("FullyConnectedOptions", {}),
            weights,
        )
    )
    model = tvmc.load(str(path), tflite_double_rounding=True)
    report = describe(model.mod, model.params, source_format="tflite")
    dense = next(c for c in report.occurrences if c.operator == "qnn.dense")
    assert report.workloads[dense.workload_id].accumulator.dtype == "int32"
    assert dense.weight.analysis.raw_bytes == weights.nbytes
    assert report.tflite_double_rounding and not report.warnings
    actual = compile_run(tmp_path, model, {"x": data}, True, target)
    np.testing.assert_array_equal(actual, (data.astype("int32") @ weights.T).astype("int8"))


def test_workload_tflite_cli_and_callbacks(tmp_path, capsys):
    from tvm.driver import flex
    from tvm.driver.flex.main import main
    from tvm.flex.workload import Report

    path = tmp_path / "policy.tflite"
    tensors = [(name, (1, 4), 0.25, 0) for name in ("x", "z", "y")]
    path.write_bytes(model_bytes("ADD", tensors, [0, 1], ("AddOptions", {})))
    args = ["workload", "show", str(path), "--tflite-double-rounding", "--json"]
    assert main(args) == 0
    report = Report.from_json(capsys.readouterr().out)
    model = flex.load(str(path), tflite_double_rounding=True)
    assert report.source_format == "tflite" and report.tflite_double_rounding
    assert report == flex.describe(model)
    callbacks = []
    package = flex.compile(
        model,
        target="llvm",
        workload_callback=callbacks.append,
        package_path=str(tmp_path / "add.tar"),
    )
    inputs = {n: np.array([[-127, -1, 1, 127]], dtype="int8") for n in ("x", "z")}
    actual = flex.run(package, device="cpu", inputs=inputs).outputs["output_0"]
    np.testing.assert_array_equal(actual, [[-128, -2, 2, 127]])
    assert callbacks == [report]


@tvm.testing.requires_llvm
def test_workload_global_average(tmp_path):
    """The rounding fix expands global pooling into several separate Relay calls."""
    from tvm.driver import flex

    path = tmp_path / "pool.tflite"
    data = np.array([[[[-2, 1, 0], [0, 0, 1]], [[0, 0, 1], [0, 1, 2]]]], "int8")
    path.write_bytes(pool_model(data.shape, (2, 2)))
    ordinary = flex.describe(flex.load(str(path)))
    assert not ordinary.warnings and not ordinary.tflite_double_rounding
    assert "nn.avg_pool2d" in [c.operator for c in ordinary.occurrences]
    model = flex.load(str(path), tflite_double_rounding=True)
    report = flex.describe(model)
    assert report.tflite_double_rounding and not report.warnings
    assert [c.operator for c in report.occurrences] == [
        "cast", "sum", "greater_equal", "add", "subtract", "where", "divide", "cast"
    ]
    total, ge = [report.workloads[c.workload_id] for c in report.occurrences[1:3]]
    assert total.reduction == {"D1": 2, "D2": 2}
    assert total.arithmetic.adds == 9 and ge.arithmetic.comparisons == 3
    result = compile_run(tmp_path, model, {"x": data}, True)
    np.testing.assert_array_equal(result, [[[[-1, 1, 1]]]])
