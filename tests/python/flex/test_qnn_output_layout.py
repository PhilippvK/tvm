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

"""Numerically check Relay QNN canonicalization on a CPU supporting mixed layouts."""

import numpy as np
import pytest
import tvm
from tvm import relay

from spatial_fixtures import HOST, run


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("data_layout,out_layout", [("NCHW", "NHWC"), ("NHWC", "NCHW")])
@pytest.mark.parametrize(
    "groups,kh,input_zp,kernel_zp",
    [
        (1, 1, 0, 0),
        (1, 1, -5, 0),
        (1, 1, 0, 3),
        (1, 3, -5, 3),
        (1, 3, -5, "channel"),
        (4, 3, -5, 0),
        (4, 3, 0, -2),
        (4, 1, -5, "channel"),
        (2, 1, -5, 3),
    ],
)
def test_qnn_output_layout(
    tmp_path, kind, data_layout, out_layout, groups, kh, input_zp, kernel_zp
):
    """Equal C, H and W hide a wrong broadcast even when type inference succeeds."""
    channels = 4 if groups == 4 else 8
    n = 2
    rng = np.random.default_rng(1808)
    x = rng.integers(-15, 16, (n, 4, channels, channels), dtype="int8")
    w = rng.integers(-15, 16, (channels, 4 // groups, kh, kh), dtype="int8")
    if kernel_zp == "channel":
        kernel_zp = np.arange(channels, dtype="int32") - 2
    pad = kh // 2
    # Compute independently of the QNN expansion, including real-zero padding.
    centered = np.pad(x.astype("int64") - input_zp, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(centered, (kh, kh), axis=(2, 3))
    filt = w.astype("int64") - np.asarray(kernel_zp).reshape(-1, 1, 1, 1)
    expected = np.concatenate(
        [
            np.einsum("ncyxij,ocij->noyx", crop, kernel)
            for crop, kernel in zip(np.split(windows, groups, axis=1), np.split(filt, groups))
        ],
        axis=1,
    )
    if data_layout == "NHWC":
        x = x.transpose(0, 2, 3, 1).copy()
    if out_layout == "NHWC":
        expected = expected.transpose(0, 2, 3, 1)
    expr = relay.qnn.op.conv2d(
        relay.var("x", shape=x.shape, dtype="int8"),
        relay.const(w.transpose(2, 3, 0, 1).copy()),
        relay.const(input_zp, "int32"),
        relay.const(kernel_zp, "int32"),
        relay.const(1.0),
        relay.const(1.0),
        channels=channels,
        groups=groups,
        kernel_size=(kh, kh),
        padding=(pad, pad),
        data_layout=data_layout,
        kernel_layout="HWOI",
        out_layout=out_layout,
        out_dtype="int32",
    )
    mod = relay.transform.InferType()(tvm.IRModule.from_expr(expr))
    mod = relay.qnn.transform.CanonicalizeOps()(mod)
    mod = relay.transform.InferType()(mod)
    with tvm.transform.PassContext(opt_level=0):
        factory = relay.build(mod, target=HOST.replace("llvm", kind))
    if kind == "c":
        library = str(tmp_path / "layout.so")
        factory.export_library(library, cc="gcc")
        factory = tvm.runtime.load_module(library)
    actual = run(factory, {"x": x})
    np.testing.assert_array_equal(actual, expected)
