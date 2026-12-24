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

"""Spatial convolution fixtures with an independent NCHW reference."""

import numpy as np
import tvm
from tvm import relay
from tvm.contrib import graph_executor

from compiler_fixtures import CPU, extract, fc

HOST = CPU.split(" -intrinsics")[0]


def sample(*, groups=1, split=False, point=False, dynamic=False, dtype="int8", zero=None, batch=1):
    """Cover boundary padding, stride, dilation and non-uniform signed inputs."""
    rng = np.random.default_rng(59)
    x = rng.integers(-12, 14, size=(batch, 4, 6, 9)).astype(dtype)
    kh, kw = (1, 1) if point else (3, 2)
    w = rng.integers(-7, 8, size=(8, 4 // groups, kh, kw)).astype(dtype)
    padded = np.pad(x.astype("int64") - (zero or 0), ((0, 0), (0, 0), (1, 0), (2, 1)))
    out_dtype = "int32" if dtype == "int8" else dtype
    window = np.lib.stride_tricks.sliding_window_view(padded, (kh, 2 * kw - 1), axis=(-2, -1))
    ref = np.concatenate(
        [
            np.einsum("ncyxij,ocij->noyx", crop[:, :, ::2, ::2, :, ::2], weight.astype("int64"))
            for crop, weight in zip(np.split(window, groups, axis=1), np.split(w, groups))
        ],
        axis=1,
    ).astype(out_dtype)
    if split:
        w = w.reshape(4, 2, kh, kw)
    var = relay.var("x", shape=x.shape, dtype=dtype)
    feed = {"x": x}
    if dynamic:
        weight = relay.var("w", shape=w.shape, dtype=dtype)
        feed["w"] = w
    else:
        weight = relay.const(w)
    options = dict(
        channels=8,
        groups=groups,
        kernel_size=(kh, kw),
        strides=(2, 2),
        padding=(1, 2, 0, 1),
        dilation=(1, 2),
        out_dtype=out_dtype,
    )
    if zero is None:
        expr = relay.nn.conv2d(var, weight, **options)
    else:
        expr = relay.qnn.op.conv2d(
            var,
            weight,
            relay.const(zero, "int32"),
            relay.const(0, "int32"),
            relay.const(0.25),
            relay.const(np.linspace(0.125, 0.5, 8, dtype="float32")),
            **options,
        )
    return tvm.IRModule.from_expr(expr), feed, ref


def single(mod, impl, target=HOST, **kwargs):
    alt = fc.Alternative("spatial", (impl,))
    group = fc.Group("op", ("call0",), (alt,))
    return extract(mod, target=target, groups=(group,), conversion_us=1, **kwargs)


def run(factory, feed):
    rt = graph_executor.GraphModule(factory["default"](tvm.cpu(0)))
    rt.run(**feed)
    return rt.get_output(0).numpy()
