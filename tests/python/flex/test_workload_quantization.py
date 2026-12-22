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

"""Preserve affine parameters, QDQ boundaries and accumulator guarantees."""

from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.workload import Accumulator, Quantization, Report, describe, constant_id

qnn = relay.qnn.op


def scale(value):
    return relay.const(value, "float32")


def zp(value):
    return relay.const(value, "int32")


def last(expr, **kwargs):
    report = describe(tvm.IRModule.from_expr(expr), **kwargs)
    assert Report.from_json(report.to_json()) == report
    return report.workloads[report.occurrences[-1].workload_id]


def test_dense_bounds_per_axis_and_zeros():
    x = relay.var("x", shape=(1, 3), dtype="uint8")
    a = np.array([[0, 1, 1], [-1, 0, 4]], dtype="int8")
    dense = qnn.dense(
        x, relay.const(a), zp(128), zp([1, -1]), scale(0.25), scale([0.125, 0.5]), units=2
    )
    report = describe(tvm.IRModule.from_expr(dense))
    (layer,) = report.occurrences
    w = report.workloads[layer.workload_id]
    assert w.op == "dense" and w.attributes["pattern"] == "qnn"
    assert w.inputs[0].logical_dtype == w.inputs[1].logical_dtype == "real"
    assert w.inputs[0].dtype == "uint8" and w.inputs[1].dtype == "int8"
    assert w.outputs[0].dtype == "int32"
    assert w.quantization == (
        Quantization("input", 0, "uint8", (0.25,), (128,)),
        Quantization("weight", 1, "int8", (0.125, 0.5), (1, -1), 0),
    )
    assert w.accumulator == Accumulator("int32", -128 * 128 * 3, 128 * 129 * 3, True)
    assert layer.weight.constant_id == constant_id(a)
    assert layer.weight.analysis.literal_zeros == 2 and layer.weight.analysis.real_zeros == 3
    with pytest.raises(ValueError, match="axis"):
        replace(w, quantization=(replace(w.quantization[1], axis=1),))


def test_possible_accumulator_overflow_and_unknown_offset():
    x = relay.var("x", shape=(1, 150000), dtype="int8")
    w = relay.var("w", shape=(2, 150000), dtype="int8")
    a = last(qnn.dense(x, w, zp(0), zp(0), scale(0.25), scale(0.5), units=2))
    assert a.accumulator.upper == 128 * 128 * 150000 and a.accumulator.fits is False
    b = last(
        qnn.dense(
            x,
            w,
            relay.var("offset", shape=(), dtype="int32"),
            zp(0),
            scale(0.25),
            scale(0.5),
            units=2,
        )
    )
    assert b.accumulator == Accumulator("int32") and b.quantization[0].zero_point is None
    ordinary = last(relay.nn.dense(x, w, out_dtype="int32"))
    assert ordinary.accumulator == a.accumulator and ordinary.id != a.id


def test_conv_hwio_axis_and_signedness():
    x = relay.var("x", shape=(1, 4, 4, 2), dtype="int8")
    w = relay.var("w", shape=(3, 3, 2, 3), dtype="int8")

    def conv(zero):
        return last(
            qnn.conv2d(
                x,
                w,
                zp(zero),
                zp(0),
                scale(0.25),
                scale([0.125, 0.5, 0.75]),
                kernel_size=(3, 3),
                channels=3,
                data_layout="NHWC",
                kernel_layout="HWIO",
            )
        )

    work = conv(0)
    assert work.op == "conv2d" and work.quantization[1].axis == 3
    assert work.accumulator == Accumulator("int32", -128 * 127 * 18, 128 * 128 * 18, True)
    assert work.id != conv(1).id


def test_qnn_add_saturation_and_scale_identity():
    x = relay.var("x", shape=(1, 3), dtype="int8")

    def add(s):
        return last(qnn.add(x, x, scale(0.5), zp(-2), scale(0.25), zp(4), scale(s), zp(-2)))

    w = add(0.5)
    assert w.op == "add" and w.arithmetic.adds == 3
    assert w.attributes["saturation"] == (-128, 127)
    assert [a.index for a in w.quantization] == [0, 1, -1]
    assert w.quantization[2].scale == (0.5,) and w.outputs[0].logical_dtype == "real"
    assert w.id != add(0.25).id


def test_requantization_preserves_rounding_policy():
    x = relay.var("x", shape=(1, 3), dtype="int32")
    expr = qnn.requantize(x, scale([0.125, 0.25, 0.5]), zp(0), scale(0.625), zp(-5), axis=-1)
    raw = last(expr)
    assert raw.quantization[0].axis == 1
    assert raw.attributes["compute_dtype"] is None and raw.attributes["rounding"] is None
    assert raw.attributes["saturation"] == (-128, 127)
    mod = tvm.IRModule.from_expr(expr).with_attr("tir.tflite_double_rounding", True)
    report = describe(mod, source_format="tflite")
    assert report.tflite_double_rounding and report.source_format == "tflite"
    w = next(iter(report.workloads.values()))
    assert w.id != raw.id and w.attributes["tflite_double_rounding"]
    assert w.attributes["rounding"] == "UPWARD" and w.attributes["compute_dtype"] == "int64"
    explicit = qnn.requantize(
        x, scale(0.5), zp(0), scale(0.25), zp(0), rounding="TONEAREST", compute_dtype="float32"
    )
    a = last(explicit)
    assert a.attributes["rounding"] == "TONEAREST" and a.attributes["compute_dtype"] == "float32"
    with pytest.raises(ValueError, match="double_rounding"):
        last(explicit, tflite_double_rounding=True)
    assert last(expr).id == raw.id


def test_qdq_and_literal_weight_are_preserved():
    x = relay.var("x", shape=(1, 3), dtype="int8")
    raw = np.array([[1, 1, 3], [2, 0, 0]], dtype="int8")
    data = qnn.dequantize(x, scale(0.25), zp(-1))
    w = qnn.dequantize(relay.const(raw), scale([0.125, 0.5]), zp([1, 2]), axis=0)
    expr = qnn.quantize(relay.nn.dense(data, w), scale(0.5), zp(0))
    report = describe(tvm.IRModule.from_expr(expr))
    assert [c.operator for c in report.occurrences] == [
        "qnn.dequantize",
        "qnn.dequantize",
        "nn.dense",
        "qnn.quantize",
    ]
    assert not report.warnings
    _, deq, dense, quant = report.occurrences
    assert report.workloads[deq.workload_id].quantization[0].axis == 0
    assert dense.weight.constant_id == constant_id(raw)
    assert dense.weight.analysis.real_zeros == 3
    core = report.workloads[dense.workload_id]
    assert core.accumulator.dtype == "float32" and core.inputs[0].dtype == "float32"
    assert report.workloads[quant.workload_id].attributes["saturation"] == (-128, 127)


def test_dynamic_scale_and_invalid_affine_metadata():
    x = relay.var("x", shape=(1, 3), dtype="int8")
    s = relay.var("s", shape=(), dtype="float32")
    assert last(qnn.dequantize(x, s, zp(1))).quantization[0].scale is None
    with pytest.raises(ValueError, match="scale"):
        last(qnn.dequantize(x, scale(0), zp(1)))
    with pytest.raises(ValueError, match="zero_point"):
        last(qnn.dequantize(x, scale(0.5), zp(129)))


def test_depthwise_output_channel_spans_two_kernel_axes():
    x = relay.var("x", shape=(1, 5, 7, 3), dtype="int8")
    a = np.broadcast_to(np.arange(6, dtype="int8").reshape(3, 2), (3, 3, 3, 2)).copy()
    expr = qnn.conv2d(
        x,
        relay.const(a),
        zp(1),
        zp([0, 1, 2, 3, 4, 5]),
        scale(0.25),
        scale([0.5] * 6),
        kernel_size=(3, 3),
        channels=6,
        groups=3,
        data_layout="NHWC",
        kernel_layout="HWOI",
    )
    report = describe(tvm.IRModule.from_expr(expr))
    assert Report.from_json(report.to_json()) == report
    (call,) = report.occurrences
    w = report.workloads[call.workload_id]
    assert w.quantization[1].axis == (2, 3)
    assert w.attributes["channel_multiplier"] == 2 and w.gemm is None
    assert call.weight.analysis.literal_zeros == 9
    assert call.weight.analysis.real_zeros == 54
