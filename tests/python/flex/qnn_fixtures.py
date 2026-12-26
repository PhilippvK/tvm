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

"""Source graphs, independent arithmetic and host execution for FLEX QNN routing tests."""

import tempfile
from pathlib import Path

import numpy as np
import tvm
from tvm import relay
from tvm.contrib import graph_executor
from tvm.flex import dispatch as d

from compiler_fixtures import extract, fc

DOUBLE = {"tir.tflite_double_rounding": True}


def host(kind="llvm"):
    return f"{kind} -device=flex_cpu -profile=host_scalar"


def execute(factory, **feed):
    """Use the same exported graph ABI for C and LLVM."""
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "host.so")
        factory.export_library(path, cc="gcc")
        rt = graph_executor.GraphModule(tvm.runtime.load_module(path)["default"](tvm.cpu()))
        rt.run(**feed)
        return tuple(rt.get_output(i).numpy() for i in range(rt.get_num_outputs()))


def double_round(acc, powers):
    """Power-of-two scales <= 1/2, TFLite rounded high product then signed right shift."""
    high = (acc.astype("int64") + 1) >> 1
    return np.sign(high) * ((np.abs(high) + (1 << (powers - 2))) >> (powers - 1))


def chain(source="NHWC", *, negative=False, expose=False, clip=False):
    """Pointwise -> bias -> requantize -> padded depthwise, with untouched public axes."""
    x = (np.arange(140) * 7 % 105 - 52).astype("int8").reshape(1, 5, 7, 4)
    wt = (np.arange(24) % 9 - 3).astype("int8").reshape(6, 4)
    dep = (np.arange(54) % 7 - 3).astype("int8").reshape(3, 3, 6)
    b = np.arange(6, dtype="int32")
    powers = np.array([3, 4, 5, 4, 3, 3], dtype="int64")
    scales = (2.0 ** -powers).astype("float32")
    total = (x.astype("int64") + 3) @ wt.astype("int64").T + b
    quantized = np.clip(double_round(total, powers) - 3, -128, 127).astype("int8")
    if clip:
        quantized = np.clip(quantized, -14, 31)
    shifted = quantized.astype("int64") + 3
    patch = np.lib.stride_tricks.sliding_window_view(
        np.pad(shifted, ((0, 0), (1, 1), (1, 1), (0, 0))), (3, 3), axis=(1, 2)
    )
    ref = np.einsum("byxcij,ijc->byxc", patch, dep.astype("int64")).astype("int32")

    def boundary(data):
        return data if source == "NHWC" else data.transpose(0, 3, 1, 2).copy()

    x = boundary(x)
    axis = source.index("C") - (4 if negative else 0)
    c, q = relay.const, relay.qnn.op
    inp = relay.var("x", shape=x.shape, dtype="int8")
    ks = c(scales * 4)
    defaults = dict(data_layout=source, channels=6, kernel_layout="HWOI", out_dtype="int32")
    y = q.conv2d(
        inp, c(wt.reshape(1, 1, 6, 4)), c(-3), c(0), c(0.25), ks, kernel_size=(1, 1), **defaults
    )
    bias = relay.nn.bias_add(y, c(b), axis=axis)
    z = q.requantize(bias, c(scales), c(0), c(1.0), c(-3), axis=axis, out_dtype="int8")
    if clip:
        z = relay.clip(z, -14, 31)
    out = q.conv2d(
        z,
        c(dep.reshape(3, 3, 6, 1)),
        c(-3),
        c(0),
        c(1.0),
        ks,
        groups=6,
        kernel_size=(3, 3),
        padding=(1, 1),
        **defaults,
    )
    outputs = relay.Tuple([out, z]) if expose else out
    refs = (boundary(ref), boundary(quantized)) if expose else (boundary(ref),)
    return tvm.IRModule.from_expr(outputs), x, refs


def layouts(mod, target, requests, **kwargs):
    """Request only the convolution layouts. Leave intermediate operators untouched."""
    report = extract(mod, target=target, pass_config=DOUBLE).assessment.report
    per_call = {}
    for index, spec in requests.items():
        call = report.occurrences[index]
        work = report.workloads[call.workload_id]
        per_call[call.id] = [fc.Implementation(layout=d.conv_layout(work, *spec))]
    return extract(mod, target=target, per_call=per_call, pass_config=DOUBLE, **kwargs)


def dense(
    *,
    zero=-5,
    weight_zero=0,
    vector=False,
    shared=False,
    k=7,
    n=5,
    m=3,
    dynamic=False,
    dtype="int8",
    scale=0.25,
):
    """Odd matrix, scalar or per-column metadata and repeated operands."""
    x = (np.arange(m * k) * 131 % 256 - 128).reshape(m, k).astype(dtype)
    w = (np.arange(n * k) * 47 % 256 - 128).reshape(n, k).astype(dtype)
    x_var = relay.var("x", shape=x.shape, dtype=dtype)
    feed = {"x": x}
    if dynamic:
        weights = relay.var("w", shape=w.shape, dtype=dtype)
        feed["w"] = w
    else:
        weights = relay.const(w)
    ws = np.array([scale / (i + 1) for i in range(n)], dtype="float32") if vector else float(scale)
    wz = np.broadcast_to(weight_zero, (n,)).astype("int32").copy() if vector else int(weight_zero)
    sx = relay.const(scale)
    zx = relay.const(zero)
    y = relay.qnn.op.dense(
        x_var,
        weights,
        zx,
        zx if shared else relay.const(wz),
        sx,
        sx if shared else relay.const(ws),
        units=n,
        out_dtype="int32",
    )
    offsets = np.broadcast_to(zero if shared else wz, (n,)).astype("int64")
    ref = (x.astype("int64") - zero) @ (w.astype("int64") - offsets[:, None]).T
    return tvm.IRModule.from_expr(y), feed, ref


def requantize_reference(values, scales, zero=-5):
    """Wide integer reference including left shifts, using TFLite's two rounds."""
    mantissa, exponent = np.frexp(np.asarray(scales, dtype="float64"))
    multiplier = np.floor(mantissa * (1 << 31) + 0.5).astype("int64")
    exponent = exponent.astype("int64")
    shift = np.maximum(0, -exponent)
    assert np.all((exponent <= 30) & (shift <= 31))
    shifted = values.astype("int64") << np.maximum(0, exponent)
    high = (shifted * multiplier + (1 << 30)) >> 31
    magnitude = (np.abs(high) + (1 << shift) // 2) >> shift
    return np.clip(np.sign(high) * magnitude + zero, -128, 127).astype("int8")


def dense_chain(
    *,
    expose=None,
    reverse=False,
    dynamic_bias=False,
    shared=False,
    one_scale=False,
    bias_value=None,
    scales=None,
    rounding="None",
):
    """Ties on both signs, saturation, asymmetric input and a per-channel quarter boundary."""
    c, q = relay.const, relay.qnn.op
    x = np.arange(-128, 128, dtype="int8")
    x = np.stack((x, np.full_like(x, -3), np.full_like(x, -3)), axis=1)
    w = np.array(
        [[1, 0, 0], [1, 1, 1], [-1, 1, -1], [2, 2, 1], [127, -128, 0], [-128, 127, 0], [1, 7, 5]],
        "int8",
    )
    b = np.array([0, 1, -2, 7, 8, -33, 1], "int32")
    if bias_value is not None:
        b.fill(bias_value)
    if scales is None:
        scales = (
            np.float32(0.25)
            if one_scale
            else np.array(
                [0.25, 0.125, 0.375, 0.0625, 0.5, 0.3125, 0.2499999850988388], dtype="float32"
            )
        )
    scales = np.asarray(scales, dtype="float32")
    acc = (x.astype("int64") + 3) @ w.astype("int64").T
    ref = requantize_reference(acc + b, scales)
    data = relay.var("x", shape=x.shape, dtype="int8")
    zero, one, scale = c(0), c(1.0), c(scales)
    y = q.dense(data, c(w), c(-3), zero, one, scale, units=len(b), out_dtype="int32")
    bias = relay.var("bias", shape=b.shape, dtype="int32") if dynamic_bias else c(b)
    v = bias + y if reverse else relay.nn.bias_add(y, bias, axis=-1)
    z = q.requantize(
        v,
        scale if shared else c(scales),
        zero if shared else c(0),
        one if shared else c(1.0),
        c(-5),
        axis=-1,
        out_dtype="int8",
        rounding=rounding,
    )
    expr = relay.Tuple([z, y if expose == "input" else v]) if expose else z
    return tvm.IRModule.from_expr(expr), x, ref


FUSE = "bias_requantize"
COVER = ("call0", "call1", "call2")


def matrix(mod, kind="llvm", *, config=DOUBLE, **kwargs):
    choices = [
        fc.Implementation(qnn="direct"),
        fc.Implementation(fuse=FUSE),
        fc.Implementation(qnn="direct", fuse=FUSE),
    ]
    return extract(
        mod, target=host(kind), per_call={"call0": choices}, pass_config=config, **kwargs
    )


def convolution_columns(kind="llvm", **kwargs):
    mod, x, refs = chain(**kwargs)
    report = extract(mod, target=host(kind), pass_config=DOUBLE).assessment.report
    first = report.workloads[report.occurrences[0].workload_id]
    last = report.workloads[report.occurrences[3].workload_id]
    out = d.conv_layout(first, "NHWC", "OHWI", "NCHW")
    inp = d.conv_layout(last, "NCHW", "OIHW", "NHWC")
    choices = {
        "call0": [
            fc.Implementation(layout=out),
            fc.Implementation(layout=out, qnn="direct", fuse=FUSE),
            fc.Implementation(layout=out, fuse=FUSE),
            fc.Implementation(qnn="direct", fuse=FUSE),
        ],
        "call3": [fc.Implementation(layout=inp), fc.Implementation(layout=inp, qnn="direct")],
    }
    return extract(mod, target=host(kind), per_call=choices, pass_config=DOUBLE), x, refs
