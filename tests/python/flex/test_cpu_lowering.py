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

"""Run scalar FLEX code on the host. Exercise both source generation and native LLVM."""

import shutil

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import relay
from tvm.contrib import graph_executor


@pytest.fixture(params=["c", "llvm"])
def kind(request):
    if request.param == "c" and not shutil.which("gcc"):
        pytest.skip("Host C compiler required to link generated C")
    return request.param


def check_graph(tmp_path, kind, expr, inputs, expected, params=None, *, rtol=0):
    target = tvm.target.Target(f"{kind} -device=flex_cpu -profile=host_scalar")
    mod = tvm.IRModule.from_expr(expr)
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    assert lib.get_lib().type_key == kind
    assert "layout_transform" not in lib.get_graph_json()
    path = str(tmp_path / "host.so")
    lib.export_library(path, **({"cc": "gcc"} if kind == "c" else {}))
    module = graph_executor.GraphModule(tvm.runtime.load_module(path)["default"](tvm.cpu(0)))
    module.run(**inputs)
    result = module.get_output(0).numpy()
    assert result.dtype == expected.dtype
    if rtol:
        np.testing.assert_allclose(result, expected, rtol=rtol, atol=0)
    else:
        np.testing.assert_array_equal(result, expected)


@tvm.testing.requires_llvm
@pytest.mark.parametrize("dtype", ["float32", "int8", "uint8", "int32"])
def test_dense_add_reshape(tmp_path, kind, dtype):
    values = np.arange(10, dtype=dtype).reshape(2, 5)
    weights = np.arange(15, dtype=dtype).reshape(3, 5)
    data = relay.var("x", shape=values.shape, dtype=dtype)
    weight = relay.var("w", shape=weights.shape, dtype=dtype)
    if dtype in ("int8", "uint8"):
        expr = relay.qnn.op.dense(
            data,
            weight,
            relay.const(3),
            relay.const(4),
            relay.const(0.25),
            relay.const(0.5),
            units=3,
        )
        expected = (values.astype("int32") - 3) @ (weights.astype("int32") - 4).T
    else:
        expr = relay.nn.dense(data, weight)
        expected = values @ weights.T
    bias = np.array([-12, 0, 3], dtype=expected.dtype)
    expr = relay.reshape(relay.nn.relu(relay.nn.bias_add(expr, relay.const(bias))), (1, 6))
    expected = np.maximum(expected + bias, 0).reshape(1, 6)
    check_graph(tmp_path, kind, expr, {"x": values}, expected, {"w": weights})


def reference_conv(data, weight, groups):
    """NCHW convolution with asymmetric padding, non-unit stride and dilation."""
    _, channels, height, width = data.shape
    outputs, inputs, kh, kw = weight.shape
    padded = np.pad(data, ((0, 0), (0, 0), (1, 2), (0, 1)))
    oh = (height + 3 - kh) // 2 + 1
    ow = width + 1 - (kw - 1) * 2
    result = np.empty((1, outputs, oh, ow), dtype=data.dtype)
    for o in range(outputs):
        start = (o // (outputs // groups)) * (channels // groups)
        for h in range(oh):
            for w in range(ow):
                window = padded[0, start : start + inputs, h * 2 : h * 2 + kh, w : w + 2 * kw : 2]
                result[0, o, h, w] = (window * weight[o]).sum()
    return result


@tvm.testing.requires_llvm
@pytest.mark.parametrize(
    "groups, kernel, layout, kernel_layout",
    [
        (1, (2, 3), "NCHW", "OIHW"),
        (1, (1, 1), "NHWC", "HWIO"),
        (2, (2, 3), "NHWC", "HWIO"),
        (4, (2, 3), "NCHW", "OIHW"),
        (4, (2, 3), "NHWC", "HWOI"),
    ],
)
def test_conv(tmp_path, kind, groups, kernel, layout, kernel_layout):
    shape = (8, 4 // groups, *kernel)
    x = (np.arange(4 * 6 * 7, dtype="float32") % 11 - 5).reshape(1, 4, 6, 7)
    w = (np.arange(np.prod(shape), dtype="float32") % 7 - 3).reshape(shape)
    expected = reference_conv(x, w, groups)
    if layout == "NHWC":
        expected = expected.transpose(0, 2, 3, 1)
        x = x.transpose(0, 2, 3, 1)
    if kernel_layout == "HWOI":
        w = w.reshape(4, 2, *kernel).transpose(2, 3, 0, 1)
    elif kernel_layout == "HWIO":
        w = w.transpose(2, 3, 1, 0)
    data = relay.var("x", shape=x.shape, dtype="float32")
    expr = relay.nn.conv2d(
        data,
        relay.const(np.ascontiguousarray(w)),
        strides=(2, 1),
        dilation=(1, 2),
        padding=(1, 0, 2, 1),
        groups=groups,
        channels=8,
        kernel_size=kernel,
        data_layout=layout,
        kernel_layout=kernel_layout,
    )
    check_graph(tmp_path, kind, expr, {"x": np.ascontiguousarray(x)}, expected)


@tvm.testing.requires_llvm
def test_pool_broadcast(tmp_path, kind):
    values = np.arange(2 * 4 * 6, dtype="float32").reshape(1, 2, 4, 6)
    x = relay.var("x", shape=values.shape, dtype="float32")
    m = relay.nn.max_pool2d(x, (2, 2), strides=(2, 2))
    a = relay.nn.avg_pool2d(x, (2, 2), strides=(2, 2))
    expr = relay.add(m, relay.nn.global_avg_pool2d(a))
    ref = values.reshape(1, 2, 2, 2, 3, 2).max(axis=(3, 5)) + values.mean(
        axis=(2, 3), keepdims=True
    )
    # CodeGenC writes the reciprocal of 6 as 1.666667e-01f.
    check_graph(tmp_path, kind, expr, {"x": values}, ref, rtol=5e-7 if kind == "c" else 0)


@tvm.testing.requires_llvm
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_mixed_qnn_conv(tmp_path, kind, groups):
    """Padding maps to real zero. Per-channel weight offsets remain distinct."""
    data = np.arange(4 * 5 * 6, dtype="uint8").reshape(1, 4, 5, 6) % 9 + 118
    weights = (
        (np.arange(8 * (4 // groups) * 2 * 3, dtype="int32") % 7 - 3)
        .astype("int8")
        .reshape(8, 4 // groups, 2, 3)
    )
    x = relay.var("x", shape=data.shape, dtype="uint8")
    zeros = np.array([1, -1] * 4, dtype="int32")
    expr = relay.qnn.op.conv2d(
        x,
        relay.const(weights),
        relay.const(122),
        relay.const(zeros),
        relay.const(0.5),
        relay.const(np.full(8, 0.25, "float32")),
        kernel_size=(2, 3),
        channels=8,
        padding=(1, 0, 2, 1),
        strides=(2, 1),
        dilation=(1, 2),
        groups=groups,
        out_dtype="int32",
    )
    ref = reference_conv(
        data.astype("int32") - 122, weights.astype("int32") - zeros[:, None, None, None], groups
    )
    check_graph(tmp_path, kind, expr, {"x": data}, ref)
