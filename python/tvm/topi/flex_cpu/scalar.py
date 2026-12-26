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

"""Direct CPU loop nests for the FLEX fallback and untuned measurement control."""

from tvm import te, tir
from ..utils import get_const_int
from .qnn import center


def schedule(outs):
    """Use the declared axes, reduction order and buffers without schedule transforms."""
    return te.create_schedule([out.op for out in outs])


def dense(data, weight, out_dtype, *, zero_points=None):
    """Last-axis contraction of data with a row-major [N, K] matrix."""
    if len(data.shape) < 2 or len(weight.shape) != 2:
        raise ValueError("flex_cpu dense requires data of rank >= 2 and a matrix")
    k = te.reduce_axis((0, data.shape[-1]), "k")
    shape = tuple(data.shape[:-1]) + (weight.shape[0],)

    def compute(*index):
        a = data[index[:-1] + (k,)]
        b = weight[index[-1], k]
        if zero_points is not None:
            a = center(a, zero_points[0], 0)
            b = center(b, zero_points[1], index[-1])
        return te.sum(a.astype(out_dtype) * b.astype(out_dtype), axis=k)

    name = "dense" if zero_points is None else "qnn_dense"
    return te.compute(shape, compute, name="flex_" + name, tag="flex_cpu." + name)


def conv2d_variant(data, weight, data_layout, kernel_layout, out_layout, groups):
    """Classify a direct unblocked convolution by its logical reduction."""
    if (
        sorted(data_layout) != sorted("NCHW")
        or sorted(kernel_layout) != sorted("OIHW")
        or sorted(out_layout) != sorted("NCHW")
    ):
        raise ValueError("flex_cpu conv2d requires unblocked NCHW and OIHW layout permutations")
    channels = get_const_int(data.shape[data_layout.index("C")])
    if groups > 1:
        return "depthwise_conv2d" if groups == channels else "grouped_conv2d"
    if all(get_const_int(weight.shape[kernel_layout.index(a)]) == 1 for a in "HW"):
        return "pointwise_conv2d"
    return "conv2d"


def conv2d(
    data,
    weight,
    out_shape,
    out_dtype,
    *,
    data_layout,
    kernel_layout,
    out_layout,
    groups,
    padding,
    strides,
    dilation,
    zero_points=None,
):
    """Explicit direct convolution. Preserve both common depthwise kernel representations."""
    variant = conv2d_variant(data, weight, data_layout, kernel_layout, out_layout, groups)
    x = dict(zip(data_layout, data.shape))
    w = dict(zip(kernel_layout, weight.shape))
    outputs = get_const_int(out_shape[out_layout.index("C")])
    channels = get_const_int(x["C"])
    if groups <= 0 or channels % groups or outputs % groups:
        raise ValueError("flex_cpu conv2d has invalid groups")
    input_group, output_group = channels // groups, outputs // groups
    dw = variant == "depthwise_conv2d"
    oi = (get_const_int(w["O"]), get_const_int(w["I"]))
    split = dw and oi == (channels, output_group)
    if not split and oi != (outputs, input_group):
        raise ValueError(f"flex_cpu conv2d cannot map kernel O,I dimensions {oi}")
    sh, sw = strides
    dh, dw_stride = dilation
    kh = te.reduce_axis((0, w["H"]), "kh")
    kw = te.reduce_axis((0, w["W"]), "kw")
    ic = None if dw else te.reduce_axis((0, input_group), "ic")
    axes = [kh, kw] if dw else [ic, kh, kw]
    has_padding = any(int(v) != 0 for v in padding)

    def compute(*indices):
        n, o, h, width = (indices[out_layout.index(a)] for a in "NCHW")
        group = o // output_group
        channel = group if dw else group * input_group + ic
        ih = h * sh + kh * dh - padding[0]
        iw = width * sw + kw * dw_stride - padding[1]
        pos = {"N": n, "C": channel, "H": ih, "W": iw}
        value = data[tuple(pos[axis] for axis in data_layout)]
        if zero_points is not None:
            value = center(value, zero_points[0], 0)
        if has_padding:
            inside = tir.all(ih >= 0, ih < x["H"], iw >= 0, iw < x["W"])
            value = tir.if_then_else(inside, value, tir.const(0, value.dtype))
        if split:
            row, col = group, o % output_group
        else:
            row, col = o, 0 if dw else ic
        pos = {"O": row, "I": col, "H": kh, "W": kw}
        kernel = weight[tuple(pos[axis] for axis in kernel_layout)]
        if zero_points is not None:
            kernel = center(kernel, zero_points[1], o)
        return te.sum(value.astype(out_dtype) * kernel.astype(out_dtype), axis=axes)

    if zero_points is not None:
        variant = "qnn_" + variant
    return te.compute(out_shape, compute, name="flex_" + variant, tag="flex_cpu." + variant)
