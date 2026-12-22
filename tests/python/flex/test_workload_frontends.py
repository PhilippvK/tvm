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

"""Offline frontend and host checks. No external model zoo or tuning is needed."""

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import relay
from tvm.driver import flex
from tvm.flex.workload import Report, describe

onnx = pytest.importorskip("onnx")
helper = onnx.helper


def load_onnx(tmp_path, nodes, inputs, output, constants=(), microsoft=False):
    versions = [helper.make_opsetid("", 13)]
    if microsoft:
        versions.append(helper.make_opsetid("com.microsoft", 1))
    graph = helper.make_graph(
        nodes,
        "example",
        inputs,
        [output],
        initializer=[onnx.numpy_helper.from_array(a, name) for name, a in constants],
    )
    model = helper.make_model(graph, opset_imports=versions)
    onnx.checker.check_model(model)
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    return flex.load(str(path))


def add_model(tmp_path, kind, output_scale=0.25):
    dtype = onnx.TensorProto.FLOAT if kind == "fp32" else onnx.TensorProto.INT8
    x, z, y = [helper.make_tensor_value_info(name, dtype, [1, 4]) for name in ("x", "z", "y")]
    params = [("s", np.array(0.25, "float32")), ("zp", np.array(0, "int8"))]
    params.append(("ys", np.array(output_scale, "float32")))
    node = helper.make_node
    if kind == "qoperator":
        nodes = [
            node(
                "QLinearAdd",
                ["x", "s", "zp", "z", "s", "zp", "ys", "zp"],
                ["y"],
                domain="com.microsoft",
            )
        ]
    elif kind == "qdq":
        nodes = [
            node("DequantizeLinear", ["x", "s", "zp"], ["a"]),
            node("DequantizeLinear", ["z", "s", "zp"], ["b"]),
            node("Add", ["a", "b"], ["c"]),
            node("QuantizeLinear", ["c", "ys", "zp"], ["y"]),
        ]
    else:
        params = ()
        nodes = [node("Add", ["x", "z"], ["y"])]
    return load_onnx(tmp_path, nodes, [x, z], y, params, kind == "qoperator")


def direct(kind):
    dtype = "float32" if kind == "fp32" else "int8"
    x, z = [relay.var(name, shape=(1, 4), dtype=dtype) for name in ("a", "b")]
    q = relay.qnn.op
    s, zp = relay.const(0.25, "float32"), relay.const(0, "int32")
    if kind == "qoperator":
        expr = q.add(x, z, s, zp, s, zp, s, zp)
    elif kind == "qdq":
        expr = q.quantize(q.dequantize(x, s, zp) + q.dequantize(z, s, zp), s, zp)
    else:
        expr = x + z
    return describe(tvm.IRModule.from_expr(expr))


def run(model, inputs, tmp_path, target="llvm"):
    package = flex.compile(model, target=target, package_path=str(tmp_path / "model.tar"))
    return flex.run(package, device="cpu", inputs=inputs).outputs["output_0"]


@tvm.testing.requires_llvm
@pytest.mark.parametrize("kind", ["fp32", "qoperator", "qdq"])
@pytest.mark.parametrize("target", ["llvm", "llvm -device=flex_cpu"])
def test_add_frontend_equivalence(tmp_path, kind, target):
    model = add_model(tmp_path, kind)
    report = describe(model.mod, model.params, source_format="onnx")
    assert Report.from_json(report.to_json()) == report
    assert not report.warnings
    assert [c.workload_id for c in report.occurrences] == [
        c.workload_id for c in direct(kind).occurrences
    ]
    dtype = "float32" if kind == "fp32" else "int8"
    a = np.array([[-127, -5, 2, 127]], dtype)
    b = np.array([[-16, 4, 0, 9]], dtype)
    expected = a + b if kind == "fp32" else np.clip(a.astype("int32") + b, -128, 127).astype("int8")
    np.testing.assert_array_equal(run(model, {"x": a, "z": b}, tmp_path, target), expected)


@tvm.testing.requires_llvm
@pytest.mark.parametrize("target", ["llvm", "llvm -device=flex_cpu"])
def test_per_channel_qlinearconv(tmp_path, target):
    make = helper.make_tensor_value_info
    dtype = onnx.TensorProto.INT8
    data = np.arange(-4, 4, dtype="int8").reshape(1, 2, 2, 2)
    weights = np.array([[1, -1], [2, 1], [0, 2]], "int8")[:, :, None, None]
    constants = [
        ("s", np.array(0.5, "float32")),
        ("z", np.array(0, "int8")),
        ("w", weights),
        ("ws", np.array([0.5, 1, 2], "float32")),
        ("wz", np.zeros(3, "int8")),
        ("ys", np.array(0.25, "float32")),
    ]
    conv = helper.make_node(
        "QLinearConv", ["x", "s", "z", "w", "ws", "wz", "ys", "z"], ["y"], kernel_shape=[1, 1]
    )
    model = load_onnx(
        tmp_path, [conv], [make("x", dtype, data.shape)], make("y", dtype, [1, 3, 2, 2]), constants
    )
    report = describe(model.mod, model.params)
    layer = next(c for c in report.occurrences if c.operator == "qnn.conv2d")
    w = report.workloads[layer.workload_id]
    assert w.quantization[1].axis == 0 and w.quantization[1].scale == (0.5, 1.0, 2.0)
    assert w.accumulator.dtype == "int32" and w.attributes["variant"] == "pointwise"
    assert layer.weight.analysis.elements == weights.size
    expected = np.einsum("nich,oi->noch", data.astype("int32"), weights[:, :, 0, 0])
    expected *= np.array([1, 2, 4], dtype="int32")[None, :, None, None]
    np.testing.assert_array_equal(run(model, {"x": data}, tmp_path, target), expected.astype("int8"))


def test_onnx_public_dtype_api(monkeypatch):
    # Some ONNX packages no longer install the legacy onnx.mapping module.
    import sys
    from tvm.relay.frontend.onnx import Cast, get_type

    if not hasattr(onnx.helper, "tensor_dtype_to_np_dtype"):
        pytest.skip("Legacy ONNX dtype mapping")
    monkeypatch.setitem(sys.modules, "onnx.mapping", None)
    assert get_type(onnx.TensorProto.BFLOAT16) == "bfloat16"
    assert get_type(onnx.TensorProto.INT8) == "int8"
    x = relay.var("x", shape=(1, 3))
    cast = Cast._impl_v6([x], {"to": onnx.TensorProto.INT32}, {})
    assert cast.attrs.dtype == "int32"


def test_onnx_cli_and_loaded_model_metadata(tmp_path, capsys):
    from tvm.driver.flex.main import main

    model = add_model(tmp_path, "qdq")
    report = flex.describe(model)
    assert report.source_format == "onnx"
    path = str(tmp_path / "model.onnx")
    args = ["workload", "show", path, "--input-shapes", "x:[1,4] z:[1,4]", "--json"]
    assert main(args) == 0
    assert Report.from_json(capsys.readouterr().out) == report
    (tmp_path / "model.onnx").write_bytes(b"malformed")
    assert main(args) == 4
    captured = capsys.readouterr()
    assert captured.err and not captured.out and "Traceback" not in captured.err


@tvm.testing.requires_llvm
@pytest.mark.parametrize("target", ["llvm", "llvm -device=flex_cpu"])
def test_distinct_onnx_rounding_boundaries(tmp_path, target):
    """Keep the inherited per-operand rounding boundary visible."""
    x = np.array([[2, -2, 6, -6]], "int8")
    inputs = {"x": x, "z": x}
    qoperator = add_model(tmp_path, "qoperator", output_scale=1.0)
    qdq = add_model(tmp_path, "qdq", output_scale=1.0)
    # Each input has scale 1/4. The exact combined result has no final ties.
    exact = (x.astype("int32") // 2).astype("int8")
    separately_rounded = (2 * ((x.astype("int32") + 2) // 4)).astype("int8")
    assert not np.array_equal(exact, separately_rounded)
    np.testing.assert_array_equal(run(qdq, inputs, tmp_path, target), exact)
    np.testing.assert_array_equal(run(qoperator, inputs, tmp_path, target), separately_rounded)
    direct_report = flex.describe(qoperator)
    qdq_report = flex.describe(qdq)
    assert direct_report.workloads.keys().isdisjoint(qdq_report.workloads)
    assert "before addition" in " ".join(direct_report.warnings)
    assert not qdq_report.warnings
    assert next(iter(direct_report.workloads.values())).attributes["rescale"] == "per_input"
