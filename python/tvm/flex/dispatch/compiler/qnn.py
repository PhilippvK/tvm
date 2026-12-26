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
from tvm import relay


def contract(work, constant_weight):
    """Derive a replayable decision from the typed physical workload."""
    if work.op != "dense" or work.attributes.get("pattern") != "qnn":
        raise ValueError("direct QNN requires qnn.dense")
    data, weight = work.inputs[:2]
    out = work.outputs[0]
    storage = (data.dtype, weight.dtype, out.dtype)
    if storage != ("int8", "int8", "int32"):
        raise ValueError("direct QNN requires signed int8 operands and int32 output")
    if len(data.shape) != 2 or len(weight.shape) != 2 or data.shape[1] != weight.shape[1]:
        raise ValueError("direct qnn.dense requires matching matrices")
    channels = out.shape[1]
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
    return dict(
        storage=storage,
        correction=correction,
        channels=channels,
        reduction=prod(work.reduction.values()),
        workload=work.id,
    )


def reduction(call, work, params, metadata):
    """Factor a symmetric weight correction into one offline INT32 vector."""
    weight = call.args[1]
    policy = contract(work, isinstance(weight, relay.Constant))
    points = list(metadata)
    correction = None
    if policy["correction"] != "centered":
        points[:2] = [relay.const(0), relay.const(0)]
    if policy["correction"] == "offline":
        w = weight.data.numpy()
        za = work.quantization[0].zero_point[0]
        correction = -za * w.sum(axis=1, dtype="int64")
        if np.any(correction < -(2 ** 31)) or np.any(correction > 2 ** 31 - 1):
            raise ValueError("direct QNN offline correction would overflow")
    body = relay.Call(call.op, params + points, call.attrs, call.type_args, call.span)
    if correction is not None:
        body = relay.nn.bias_add(body, relay.const(correction.astype("int32")), axis=1)
    return body, policy
