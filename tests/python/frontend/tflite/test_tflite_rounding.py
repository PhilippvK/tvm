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
    """Emit one quantized operator. The last tensor is the result."""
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
        "OperatorCode", BuiltinCode=code, DeprecatedBuiltinCode=code,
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
