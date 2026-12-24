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

"""Translate type-checked Relay calls to target-independent operation counts."""

from dataclasses import replace
import math

from .schema import Accumulator, Arithmetic, Gemm, Workload


def _product(dims):
    return math.prod(dims) if all(isinstance(d, int) for d in dims) else None


def _size(dim):
    return dim if isinstance(dim, int) else None


def _axes(tensor, labels):
    return replace(tensor, axes=tuple(labels))


def _broadcast(tensor, output):
    leading = len(output.shape) - len(tensor.shape)
    aligned = (1,) * leading + tensor.shape
    return tuple(
        i
        for i, (src, dst) in enumerate(zip(aligned, output.shape))
        if i < leading or (src == 1 and isinstance(dst, int) and dst != 1)
    )


def _padding(pad):
    if len(pad) == 1:
        return pad * 4
    if len(pad) == 2:
        return pad * 2
    return pad


def _conv(attrs, inputs, out, count):
    data = attrs["data_layout"]
    result = attrs["out_layout"] or data
    kernel = attrs["kernel_layout"]
    if (
        sorted(data) != sorted("NCHW")
        or sorted(result) != sorted(data)
        or sorted(kernel) != sorted("OIHW")
    ):
        return None
    x, w = _axes(inputs[0], data), _axes(inputs[1], kernel)
    y = _axes(out, result)
    channels = _size(x.shape[data.index("C")])
    oc = _size(y.shape[result.index("C")])
    groups = attrs["groups"]
    if (channels is not None and channels % groups) or (oc is not None and oc % groups):
        return None
    per_group = channels // groups if channels is not None else None
    n = oc // groups if oc is not None else None
    kh, kw = (w.shape[kernel.index(axis)] for axis in "HW")
    reduction = {"KH": kh, "KW": kw}
    if groups > 1 and channels is None:
        # Distinguishing grouped and depthwise needs the number of input channels.
        return None
    depthwise = groups > 1 and channels == groups
    gemm = None
    if depthwise:
        variant = "depthwise"
    else:
        reduction["IC"] = per_group
        m = _product(tuple(y.shape[result.index(axis)] for axis in "NHW"))
        gemm = Gemm(groups, m, n, _product(tuple(reduction.values())))
        variant = "grouped" if groups > 1 else "pointwise" if kh == kw == 1 else "regular"
    attributes = {
        "variant": variant,
        "data_layout": data,
        "kernel_layout": kernel,
        "out_layout": result,
        "groups": groups,
        "channel_multiplier": n if depthwise else None,
        "kernel_size": (kh, kw),
        "padding": _padding(attrs["padding"]),
        "strides": attrs["strides"],
        "dilation": attrs["dilation"],
    }
    macs = _product((count, *reduction.values()))
    return Workload(
        "depthwise_conv2d" if depthwise else "conv2d",
        (x, w) + inputs[2:],
        (y,),
        Arithmetic(count, macs, 0, 0, 0),
        attributes,
        reduction,
        gemm,
        Accumulator(out.dtype),
    )


_POOL = ("nn.max_pool2d", "nn.avg_pool2d", "nn.global_max_pool2d", "nn.global_avg_pool2d")


def _pool(name, attrs, inputs, out, count):
    layout = attrs["layout"]
    result = attrs["out_layout"] or layout
    if sorted(layout) != sorted("NCHW") or sorted(result) != sorted(layout):
        return None
    x = _axes(inputs[0], layout)
    avg = "avg" in name
    if "global" in name:
        kh, kw = (x.shape[layout.index(axis)] for axis in "HW")
    else:
        kh, kw = attrs["pool_size"]
    size = _product((kh, kw))
    steps = _product((count, max(0, size - 1) if size is not None else None))
    attributes = {
        "layout": layout,
        "out_layout": result,
        "pool_size": (kh, kw),
        "padding": _padding(attrs.get("padding", (0, 0))),
        "strides": attrs.get("strides", (1, 1)),
        "dilation": attrs.get("dilation", (1, 1)),
        "ceil_mode": bool(attrs.get("ceil_mode", False)),
    }
    if avg:
        attributes["count_include_pad"] = bool(attrs.get("count_include_pad", False))
    return Workload(
        name[3:],
        (x,),
        (_axes(out, result),),
        Arithmetic(count, 0, steps if avg else 0, 0 if avg else steps, count if avg else 0),
        attributes,
        {"KH": kh, "KW": kw},
    )


def _transform(name, attrs, x, out, count):
    if name in ("reshape", "nn.batch_flatten"):
        if all(isinstance(d, int) for d in out.shape):
            attrs = {"newshape": out.shape}
        else:
            attrs = {**attrs, "result_shape": out.shape}
    elif name == "transpose":
        axes = attrs["axes"]
        rank = len(x.shape)
        attrs = {
            "axes": tuple(reversed(range(rank))) if axes is None else tuple(a % rank for a in axes)
        }
    return Workload(name.removeprefix("nn."), (x,), (out,), Arithmetic(count, 0, 0, 0, 0), attrs)


def _reduction(name, attrs, x, out, count):
    rank = len(x.shape)
    axes = attrs["axis"]
    selected = set(range(rank)) if axes is None else {a % rank for a in axes}
    if attrs.get("exclude", False):
        selected = set(range(rank)) - selected
    labels = tuple(f"D{i}" for i in range(rank))
    axes = tuple(sorted(selected))
    domain = {labels[i]: x.shape[i] for i in axes}
    size = _product(tuple(domain.values()))
    steps = _product((count, max(0, size - 1) if size is not None else None))
    keep = bool(attrs["keepdims"])
    result = labels if keep else tuple(label for i, label in enumerate(labels) if i not in selected)
    return Workload(
        name,
        (_axes(x, labels),),
        (_axes(out, result),),
        Arithmetic(count, 0, steps, 0, count if name == "mean" else 0),
        {"axis": axes, "keepdims": keep},
        domain,
    )


def operation(name, attrs, inputs, outputs):
    """Describe one Relay call. Keep unknown operators and their ports visible."""
    out = outputs[0]
    count = _product(out.shape)
    if name == "nn.conv2d":
        conv = _conv(attrs, inputs, out, count)
        if conv is not None:
            return conv
    if name in _POOL:
        pooled = _pool(name, attrs, inputs, out, count)
        if pooled is not None:
            return pooled
    if name in (
        "reshape",
        "nn.batch_flatten",
        "transpose",
        "cast",
        "squeeze",
        "expand_dims",
        "layout_transform",
    ):
        return _transform(name, attrs, inputs[0], out, count)
    if name in ("nn.pad", "sliding_window"):
        return Workload(
            name.removeprefix("nn."), inputs, outputs, Arithmetic(count, 0, 0, 0, 0), attrs
        )
    if name == "nn.softmax":
        # Stable softmax uses one max and one sum per row. Subtractions
        # count as adds. Arithmetic has no slot for the elementwise exp.
        shape = out.shape
        labels = tuple(f"D{i}" for i in range(len(shape)))
        axis = attrs["axis"] % len(shape)
        rows = _product(shape[:axis] + shape[axis + 1 :])
        steps = None if count is None else max(0, count - rows)
        adds = None if count is None else count + steps
        return Workload(
            "softmax",
            (_axes(inputs[0], labels),),
            (_axes(out, labels),),
            Arithmetic(count, 0, adds, steps, count),
            {"axis": axis},
            {labels[axis]: shape[axis]},
        )
    if name == "nn.bias_add":
        return Workload(
            "bias_add",
            inputs,
            outputs,
            Arithmetic(count, 0, count, 0, 0),
            {"axis": attrs["axis"] % len(out.shape)},
        )
    if name in ("nn.relu", "clip"):
        comparisons = _product((count, 2 if name == "clip" else 1))
        return Workload(
            name.removeprefix("nn."),
            inputs,
            outputs,
            Arithmetic(count, 0, 0, comparisons, 0),
            attrs,
        )
    if name in ("sum", "mean"):
        return _reduction(name, attrs, inputs[0], out, count)
    if name == "where":
        return Workload(name, inputs, outputs, Arithmetic(count, 0, 0, 0, 0))
    compares = ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal")
    if name in ("add", "subtract", "multiply", "divide", *compares):
        broadcast = tuple(_broadcast(t, out) for t in inputs[:2])
        counts = Arithmetic(
            count,
            0,
            count if name in ("add", "subtract") else 0,
            count if name in compares else 0,
            count if name == "divide" else 0,
            count if name == "multiply" else 0,
        )
        return Workload(name, inputs, outputs, counts, {"broadcast_axes": broadcast})
    if name == "nn.dense":
        x, weights = inputs[:2]
        prefix = tuple(f"M{i}" for i in range(len(x.shape) - 1))
        m, n, k = _product(x.shape[:-1]), _size(weights.shape[0]), _size(x.shape[-1])
        named = (_axes(x, prefix + ("K",)), _axes(weights, "NK")) + inputs[2:]
        return Workload(
            "dense",
            named,
            (_axes(out, prefix + ("N",)),),
            Arithmetic(count, _product((count, k)), 0, 0, 0),
            reduction={"K": x.shape[-1]},
            gemm=Gemm(1, m, n, k),
            accumulator=Accumulator(out.dtype),
        )
    return Workload(
        name,
        inputs,
        outputs,
        Arithmetic(count, None, None, None, None, None),
        attrs,
        supported=False,
    )
