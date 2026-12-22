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


def operation(name, attrs, inputs, outputs):
    """Describe one Relay call. Keep unknown operators and their ports visible."""
    out = outputs[0]
    count = _product(out.shape)
    if name == "add":
        broadcast = tuple(_broadcast(t, out) for t in inputs[:2])
        return Workload(
            "add", inputs, outputs, Arithmetic(count, 0, count, 0, 0), {"broadcast_axes": broadcast}
        )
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
        name, inputs, outputs, Arithmetic(count, None, None, None, None), attrs, supported=False
    )
