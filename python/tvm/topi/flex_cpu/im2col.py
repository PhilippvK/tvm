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

"""Signed convolution through an explicit, optionally tiled patch matrix."""

from tvm import te, tir


def geometry(attrs, data_shape, packed_shape):
    """Check physical shapes on both sides of the internal Relay operator."""
    data_layout = str(attrs["data_layout"])
    out_layout = str(attrs["out_layout"])
    order = str(attrs["order"])
    if any(sorted(s) != sorted("NCHW") for s in (data_layout, out_layout)) or order not in (
        "HWI",
        "IHW",
    ):
        raise ValueError("invalid im2col axes")
    x = dict(zip(data_layout, map(int, data_shape)))
    h, w = map(int, attrs["kernel_size"])
    dy, dx = map(int, attrs["dilation"])
    sy, sx = map(int, attrs["strides"])
    top, left, bottom, right = map(int, attrs["padding"])
    n = int(attrs["channels"])
    if min(*x.values(), h, w, dy, dx, sy, sx, n) < 1 or min(top, left, bottom, right) < 0:
        raise ValueError("invalid im2col geometry")
    oh = (x["H"] + top + bottom - 1 - (h - 1) * dy) // sy + 1
    ow = (x["W"] + left + right - 1 - (w - 1) * dx) // sx + 1
    no, ko, ni, ki = map(int, packed_shape)
    k = h * w * x["C"]
    if min(oh, ow, ni, ki) < 1 or no != (n + ni - 1) // ni or ko != (k + ki - 1) // ki:
        raise ValueError("inconsistent im2col packing")
    out = {"N": x["N"], "C": n, "H": oh, "W": ow}
    return tuple(out[c] for c in out_layout)


def im2col(attrs, data, weight, correction):
    """Flatten HWI or IHW consistently and gather the halo in the quantized domain."""
    data_layout = str(attrs["data_layout"])
    out_layout = str(attrs["out_layout"])
    shape = geometry(attrs, data.shape, weight.shape)
    x = dict(zip(data_layout, map(int, data.shape)))
    y = dict(zip(out_layout, shape))
    kh, kw = map(int, attrs["kernel_size"])
    dy, dx = map(int, attrs["dilation"])
    sy, sx = map(int, attrs["strides"])
    top, left, _, _ = map(int, attrs["padding"])
    zero = tir.const(int(attrs["zero"]), "int8")
    _, ko, ni, ki = map(int, weight.shape)
    c = x["C"]
    oh, ow = y["H"], y["W"]
    k = kh * kw * c
    order = str(attrs["order"])

    def gather(m, r):
        b = m // (oh * ow)
        if order == "HWI":
            ry, rx, i = r // (kw * c), r // c % kw, r % c
        else:
            i, ry, rx = r // (kh * kw), r // kw % kh, r % kw
        h = m // ow % oh * sy + ry * dy - top
        w = m % ow * sx + rx * dx - left
        axes = {"N": b, "C": i, "H": h, "W": w}
        inside = tir.all(r < k, h >= 0, w >= 0, h < x["H"], w < x["W"])
        # Padding uses the activation zero point. Padded weight lanes are zero.
        return tir.if_then_else(inside, data[tuple(axes[a] for a in data_layout)], zero)

    a = te.compute((y["N"] * oh * ow, ko * ki), gather, name="flex_patch")
    r = te.reduce_axis((0, ko * ki), "k")

    def update(*indices):
        axes = dict(zip(out_layout, indices))
        m = (axes["N"] * oh + axes["H"]) * ow + axes["W"]
        o = axes["C"]
        w = weight[o // ni, r // ki, o % ni, r % ki]
        return te.sum(a[m, r].astype("int32") * w.astype("int32"), axis=r, init=correction[o])

    return te.compute(shape, update, name="flex_patch_conv")
