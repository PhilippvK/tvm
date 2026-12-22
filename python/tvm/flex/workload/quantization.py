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

"""Affine metadata and worst-case pre-bias bounds, independent of target policies."""

from dataclasses import replace
import math

from .operators import operation
from .schema import Accumulator, Quantization, integer_range


_QNN_CORES = {"qnn.dense": "nn.dense", "qnn.conv2d": "nn.conv2d", "qnn.add": "add"}
_CONVERSIONS = ("qnn.dequantize", "qnn.quantize", "qnn.requantize")


def _parameter(value, cast):
    if value is None:
        return None
    if value.ndim > 1:
        raise ValueError("Expected a scalar or vector quantization parameter")
    return tuple(map(cast, value.ravel()))


def _parameters(name, attrs, inputs, out, values):
    def affine(role, index, s, z, axis=None):
        data = inputs[index] if index >= 0 else out
        scale = _parameter(values[s], float)
        zero = _parameter(values[z], int)
        vector = any(inputs[i].shape not in ((), (1,)) for i in (s, z))
        if not vector:
            axis = None
        elif isinstance(axis, int) and axis < 0:
            axis += len(data.shape)
        return Quantization(role, index, data.dtype, scale, zero, axis)

    if name in ("qnn.conv2d", "qnn.dense"):
        channel = 0
        if name == "qnn.conv2d":
            kernel = attrs["kernel_layout"]
            channel = kernel.index("O")
            oc = out.shape[(attrs["out_layout"] or attrs["data_layout"]).index("C")]
            if attrs["groups"] > 1 and inputs[1].shape[channel] != oc:
                channel = (channel, kernel.index("I"))
        return (affine("input", 0, 4, 2), affine("weight", 1, 5, 3, channel))
    if name == "qnn.add":
        return (
            affine("lhs", 0, 2, 3, attrs["lhs_axis"]),
            affine("rhs", 1, 4, 5, attrs["rhs_axis"]),
            affine("output", -1, 6, 7),
        )
    if name == "qnn.quantize":
        return (affine("output", -1, 1, 2, attrs["axis"]),)
    data = affine("input", 0, 1, 2, attrs["axis"])
    if name == "qnn.dequantize":
        return (data,)
    return (data, affine("output", -1, 3, 4))


def _settings(attrs, double_rounding):
    result = {"tflite_double_rounding": double_rounding}
    for key, required in (("rounding", "UPWARD"), ("compute_dtype", "int64")):
        requested = attrs.get(key, "None")
        if double_rounding:
            if requested not in ("None", required):
                raise ValueError(f"tir.tflite_double_rounding requires {key}={required}")
            result[key] = required
        else:
            # Relay can defer the selection to its enclosing config and target.
            result[key] = None if requested == "None" else requested
    return result


def _accumulator(work):
    dtype = work.outputs[0].dtype
    unknown = Accumulator(dtype)
    if not all(t.dtype.startswith(("int", "uint")) for t in (*work.inputs[:2], work.outputs[0])):
        return unknown
    if not all(isinstance(d, int) for d in work.reduction.values()):
        return unknown
    k = math.prod(work.reduction.values())
    ranges = []
    for i, t in enumerate(work.inputs[:2]):
        zero = work.quantization[i].zero_point if work.quantization else (0,)
        if zero is None:
            return unknown
        low, high = integer_range(t.dtype)
        ranges.append((low - max(zero), high - min(zero)))
    products = [a * b for a in ranges[0] for b in ranges[1]]
    lower, upper = k * min(products), k * max(products)
    low, high = integer_range(dtype)
    return Accumulator(dtype, lower, upper, low <= lower and upper <= high)


def describe_call(name, attrs, inputs, outputs, values, double_rounding):
    """Keep QDQ boundaries explicit, even when both sides use the same scale."""
    work = operation(_QNN_CORES.get(name, name), attrs, inputs, outputs)
    if name in _CONVERSIONS or (name in _QNN_CORES and work.supported):
        params = _parameters(name, attrs, inputs, outputs[0], values)
        metadata = {} if name in _CONVERSIONS else dict(work.attributes)
        metadata["pattern"] = "qnn"
        tensors, results = list(work.inputs), list(work.outputs)
        for q in params:
            if q.index == -1:
                results[0] = replace(results[0], logical_dtype="real")
                metadata["saturation"] = integer_range(q.dtype)
            else:
                tensors[q.index] = replace(tensors[q.index], logical_dtype="real")
        if name == "qnn.add":
            metadata["rescale"] = "per_input"
        if name in ("qnn.requantize", "qnn.add"):
            metadata.update(_settings(attrs, double_rounding))
        if name == "qnn.quantize":
            metadata["rounding"] = "TONEAREST"
        work = replace(
            work,
            op=name[4:] if name in _CONVERSIONS else work.op,
            inputs=tensors,
            outputs=results,
            attributes=metadata,
            quantization=params,
            supported=True,
        )
    if work.accumulator is not None:
        work = replace(work, accumulator=_accumulator(work))
    return work
