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

"""Named axes, grouped reductions and nominal counts before target rewrites."""

import pytest
import tvm
from tvm import relay
from tvm.flex.workload import Arithmetic, Gemm, describe


def work(expr):
    report = describe(tvm.IRModule.from_expr(expr))
    assert not report.warnings
    return report.workloads[report.occurrences[-1].workload_id]


def test_batched_dense_and_symbolic_batch():
    weight = relay.var("w", shape=(7, 11))
    for batch, m in ((3, 6), (tvm.tir.Any(), None)):
        x = relay.var("x", shape=(batch, 2, 11))
        w = work(relay.nn.dense(x, weight))
        assert w.op == "dense" and w.gemm == Gemm(1, m, 7, 11)
        assert w.reduction == {"K": 11}
        assert w.inputs[1].axes == ("N", "K") and w.outputs[0].axes[-1] == "N"
        assert w.accumulator.dtype == "float32" and w.accumulator.fits is None
        assert w.arithmetic == Arithmetic(42 if m else None, 462 if m else None, 0, 0, 0)


def test_broadcast_add():
    a = relay.var("a", shape=(2, 1, 5))
    b = relay.var("b", shape=(3, 1))
    w = work(relay.add(a, b))
    assert w.attributes["broadcast_axes"] == ((1,), (0, 2))
    assert w.gemm is None and not w.reduction
    assert w.arithmetic == Arithmetic(30, 0, 30, 0, 0)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_grouped_conv(layout):
    x = relay.var("x", shape=(2, 4, 8, 7) if layout == "NCHW" else (2, 8, 7, 4))
    weight = relay.var("w", shape=(10, 2, 3, 2))
    w = work(
        relay.nn.conv2d(
            x,
            weight,
            strides=(2, 1),
            padding=(1, 2, 0, 1),
            dilation=(2, 1),
            groups=2,
            channels=10,
            data_layout=layout,
        )
    )
    assert w.op == "conv2d" and w.attributes["variant"] == "grouped"
    assert w.attributes["padding"] == (1, 2, 0, 1)
    assert w.attributes["dilation"] == (2, 1)
    assert w.attributes["strides"] == (2, 1)
    assert w.inputs[0].axes == w.outputs[0].axes == tuple(layout)
    assert w.inputs[1].axes == tuple("OIHW")
    assert w.gemm == Gemm(2, 54, 5, 12)
    assert w.reduction == {"KH": 3, "KW": 2, "IC": 2}
    assert w.arithmetic == Arithmetic(540, 6480, 0, 0, 0)


def test_pointwise_and_regular_normalization():
    x = relay.var("x", shape=(2, 4, 8, 7))
    weight = relay.var("w", shape=(5, 4, 1, 1))
    w = work(relay.nn.conv2d(x, weight))
    assert w.attributes["variant"] == "pointwise"
    assert w.gemm == Gemm(1, 112, 5, 4)
    assert (
        w.id
        == work(relay.nn.conv2d(x, weight, channels=5, kernel_size=(1, 1), out_layout="NCHW")).id
    )
    assert w.id != work(relay.nn.conv2d(x, weight, strides=2)).id
    other = relay.var("other", shape=(5, 4, 3, 3))
    regular = work(relay.nn.conv2d(x, other, padding=(1, 1)))
    assert regular.attributes["variant"] == "regular"
    assert regular.gemm == Gemm(1, 112, 5, 36)
    assert regular.id != work(relay.nn.conv2d(x, other, padding=(0, 2, 2, 0))).id
    altered = work(relay.nn.conv2d(x, other, padding=(1, 1), out_layout="NHWC"))
    assert altered.outputs[0].axes == tuple("NHWC") and altered.gemm == regular.gemm


@pytest.mark.parametrize(
    "layout,shape", [("OIHW", (6, 1, 3, 3)), ("HWOI", (3, 3, 3, 2)), ("HWIO", (3, 3, 1, 6))]
)
def test_depthwise_multiplier(layout, shape):
    x = relay.var("x", shape=(1, 7, 9, 3))
    weight = relay.var("w", shape=shape)
    w = work(
        relay.nn.conv2d(
            x,
            weight,
            groups=3,
            channels=6,
            data_layout="NHWC",
            kernel_layout=layout,
            kernel_size=(3, 3),
        )
    )
    assert w.op == "depthwise_conv2d" and w.gemm is None
    assert w.attributes["channel_multiplier"] == 2 and w.attributes["groups"] == 3
    assert w.reduction == {"KH": 3, "KW": 3}
    assert w.arithmetic == Arithmetic(210, 1890, 0, 0, 0)


def test_dynamic_batch():
    x = relay.var("x", shape=(tvm.tir.Any(), 4, 7, 7))
    weight = relay.var("w", shape=(8, 4, 3, 3))
    w = work(relay.nn.conv2d(x, weight))
    assert w.gemm == Gemm(1, None, 8, 36)
    assert w.arithmetic == Arithmetic(None, None, 0, 0, 0)


def test_pooling_reductions_and_padding():
    x = relay.var("x", shape=(1, 3, 6, 7))
    kwargs = {"pool_size": (2, 3), "strides": (2, 2), "padding": (0, 1), "ceil_mode": True}
    maximum = work(relay.nn.max_pool2d(x, **kwargs))
    avg = work(relay.nn.avg_pool2d(x, **kwargs))
    assert maximum.op == "max_pool2d" and avg.op == "avg_pool2d"
    assert maximum.gemm is None and avg.gemm is None
    assert maximum.reduction == avg.reduction == {"KH": 2, "KW": 3}
    assert maximum.arithmetic == Arithmetic(36, 0, 0, 180, 0)
    assert avg.arithmetic == Arithmetic(36, 0, 180, 0, 36)
    assert avg.attributes["ceil_mode"] is True and avg.attributes["count_include_pad"] is False
    assert avg.id != work(relay.nn.avg_pool2d(x, **kwargs, count_include_pad=True)).id
    global_avg = work(relay.nn.global_avg_pool2d(x))
    assert global_avg.arithmetic == Arithmetic(3, 0, 123, 0, 3)


def test_reshape_and_epilogues():
    x = relay.var("x", shape=(2, 3, 4))
    bias = relay.var("bias", shape=(3,))
    flat = work(relay.reshape(x, (0, -1)))
    assert flat.op == "reshape" and flat.attributes["newshape"] == (2, 12)
    assert flat.id == work(relay.reshape(x, (2, 12))).id
    assert flat.arithmetic == Arithmetic(24, 0, 0, 0, 0)
    epilogue = work(relay.nn.bias_add(x, bias, axis=-2))
    assert epilogue.attributes["axis"] == 1
    assert epilogue.arithmetic == Arithmetic(24, 0, 24, 0, 0)
    assert work(relay.nn.relu(x)).arithmetic == Arithmetic(24, 0, 0, 24, 0)
    assert work(relay.clip(x, 0, 6)).attributes["a_max"] == 6.0
    assert work(relay.transpose(x)).attributes["axes"] == (2, 1, 0)


def test_blocked_layout_is_reported_conservatively():
    x = relay.var("x", shape=(1, 2, 7, 7, 4))
    report = describe(tvm.IRModule.from_expr(relay.nn.max_pool2d(x, (2, 2), layout="NCHW4c")))
    w = next(iter(report.workloads.values()))
    assert not w.supported and w.arithmetic.comparisons is None and report.warnings


def test_reduction_axes_and_conditional():
    x = relay.var("x", shape=(2, 3, 4))
    a = work(relay.sum(x, axis=(0, -1), keepdims=True))
    b = work(relay.sum(x, axis=(1,), keepdims=True, exclude=True))
    assert a.id == b.id and a.reduction == {"D0": 2, "D2": 4}
    assert a.arithmetic == Arithmetic(3, 0, 21, 0, 0)
    mean = work(relay.mean(x))
    assert mean.arithmetic == Arithmetic(1, 0, 23, 0, 1)
    dyn = relay.var("x", shape=(1, tvm.tir.Any(), 3))
    assert work(relay.sum(dyn, axis=1)).arithmetic == Arithmetic(3, 0, None, 0, 0)
    sign = relay.greater_equal(x, relay.const(0.0))
    assert work(sign).arithmetic.comparisons == 24
    assert work(relay.where(sign, x, x)).arithmetic == Arithmetic(24, 0, 0, 0, 0)


def test_window_and_softmax():
    x = relay.var("image", shape=(1, 5, 7, 3), dtype="int8")
    padded = relay.nn.pad(x, ((0, 0), (1, 1), (0, 0), (0, 0)), -128)
    assert work(padded).arithmetic == Arithmetic(147, 0, 0, 0, 0)
    w = work(relay.sliding_window(padded, 1, (3, 3, 3), (2, 2, 3)))
    assert w.op == "sliding_window" and w.attributes["strides"] == (2, 2, 3)
    assert w.arithmetic == Arithmetic(243, 0, 0, 0, 0)
    scores = relay.var("scores", shape=(2, 3))
    s = work(relay.nn.softmax(scores, axis=-1))
    assert s.op == "softmax" and s.attributes == {"axis": 1}
    assert s.arithmetic == Arithmetic(6, 0, 10, 4, 6)
    assert s.reduction == {"D1": 3}
    dynamic = work(relay.nn.softmax(relay.var("scores", shape=(tvm.tir.Any(), 3))))
    assert dynamic.arithmetic == Arithmetic(None, 0, None, None, None)
