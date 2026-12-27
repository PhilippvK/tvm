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

"""Checked, opt-in preservation of a QNN reduction within a FLEX primitive."""

from math import prod

import numpy as np
import tvm
from tvm import relay
from ..layouts import conv_geometry


def contract(work, constant_weight):
    """Derive a replayable decision from the typed physical workload."""
    if (
        work.op not in ("dense", "conv2d", "depthwise_conv2d")
        or work.attributes.get("pattern") != "qnn"
    ):
        raise ValueError("direct QNN requires qnn.dense or qnn.conv2d")
    data, weight = work.inputs[:2]
    out = work.outputs[0]
    storage = (data.dtype, weight.dtype, out.dtype)
    if storage != ("int8", "int8", "int32"):
        raise ValueError("direct QNN requires signed int8 operands and int32 output")
    axis = 1
    if work.op == "dense":
        if len(data.shape) != 2 or len(weight.shape) != 2 or data.shape[1] != weight.shape[1]:
            raise ValueError("direct qnn.dense requires matching matrices")
    else:
        conv_geometry(work)
        axis = work.attributes["out_layout"].index("C")
    channels = out.shape[axis]
    if not all(type(n) is int and n > 0 for t in (data, weight, out) for n in t.shape):
        raise ValueError("direct QNN requires positive static extents")
    qa, qw = work.quantization
    for q, n in ((qa, 1), (qw, channels)):
        if (
            not q.scale
            or not q.zero_point
            or len(q.scale) not in (1, n)
            or len(q.zero_point) not in (1, n)
        ):
            raise ValueError("direct QNN requires static scalar or per-channel metadata")
    if not work.accumulator or not work.accumulator.fits:
        raise ValueError("direct QNN may overflow int32")
    za = qa.zero_point[0]
    correction = "centered"
    if not any(qw.zero_point):
        if not za:
            correction = "symmetric"
        elif constant_weight:
            correction = "offline"
    padding = "none"
    if work.op != "dense" and any(work.attributes["padding"]):
        padding = "prepad" if correction == "offline" else "guard"
    return dict(
        axis=axis,
        padding=padding,
        storage=storage,
        correction=correction,
        channels=channels,
        reduction=prod(work.reduction.values()),
        workload=work.id,
    )


def correction(work, weight, channels):
    """Return the signed dot correction in INT64, before bias composition."""
    if work.op != "dense":
        layout = work.attributes["kernel_layout"]
        # Flatten O,I in that order. In a split depthwise kernel I is
        # the multiplier, so the resulting rows are still in output order.
        weight = weight.transpose(tuple(layout.index(c) for c in "OIHW")).reshape(channels, -1)
    return -work.quantization[0].zero_point[0] * weight.sum(axis=1, dtype="int64")


def checked_bias(offset, bias=0):
    """Narrow only after checking every channel in widened arithmetic."""
    value = offset.astype("int64") + bias
    if np.any(value < -(2 ** 31)) or np.any(value > 2 ** 31 - 1):
        raise ValueError("direct QNN offline correction would overflow")
    return value.astype("int32")


def raw_reduction(call, work, params, metadata):
    """Expose the signed reduction and its compensation separately for CRT packing."""
    weight = call.args[1]
    policy = contract(work, isinstance(weight, relay.Constant))
    operands = list(params)
    attrs = call.attrs
    points = list(metadata)
    offset = None
    if policy["correction"] != "centered":
        points[:2] = [relay.const(0), relay.const(0)]
    if policy["correction"] == "offline":
        za = work.quantization[0].zero_point[0]
        if policy["padding"] == "prepad":
            # The factored dot uses input zero point 0. Real zero at every
            # excluded sample must still contribute za before compensation.
            top, left, bottom, right = work.attributes["padding"]
            pads = {"H": (top, bottom), "W": (left, right)}
            widths = [pads.get(c, (0, 0)) for c in work.attributes["data_layout"]]
            operands[0] = relay.nn.pad(operands[0], widths, relay.const(za, "int8"))
            options = {str(k): attrs[k] for k in attrs.keys()}
            options["padding"] = (0, 0, 0, 0)
            attrs = tvm.ir.make_node(str(attrs.type_key), **options)
        offset = correction(work, weight.data.numpy(), policy["channels"])
    body = relay.Call(call.op, operands + points, attrs, call.type_args, call.span)
    return body, policy, offset


def reduction(call, work, params, metadata):
    """Factor a symmetric weight correction into one offline INT32 vector."""
    body, policy, offset = raw_reduction(call, work, params, metadata)
    if offset is not None:
        body = relay.nn.bias_add(body, relay.const(checked_bias(offset)), axis=policy["axis"])
    return body, policy
