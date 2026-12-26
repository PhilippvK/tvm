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

"""Signed FLEX QNN reduction contracts shared by direct dense and convolution."""

from tvm import te, tir
from ..utils import get_const_int


def _scalar(tensor):
    """Recognize only a literal. Runtime scalars and shared operands can be placeholders."""
    if not tensor.shape and isinstance(tensor.op, te.ComputeOp):
        value = tensor.op.body[0]
        if isinstance(value, tir.IntImm):
            return int(value)
    return None


def parameters(inputs, out_type, channels, terms):
    """Validate the raw six-operand QNN ABI, independent of Relay fusion patterns."""
    if len(inputs) != 6:
        raise ValueError("flex_cpu direct QNN requires a raw reduction and a separate epilogue")
    data, weight, za, zw, sa, sw = inputs
    if data.dtype != "int8" or weight.dtype != "int8" or out_type.dtype != "int32":
        raise ValueError("flex_cpu direct QNN requires signed int8 operands and int32 output")
    if min(channels, terms) < 1:
        raise ValueError("flex_cpu direct QNN requires positive static extents")
    for tensor, dtype, count in (
        (za, "int32", 1),
        (zw, "int32", channels),
        (sa, "float32", 1),
        (sw, "float32", channels),
    ):
        shape = tuple(get_const_int(n) for n in tensor.shape)
        if tensor.dtype != dtype or shape not in ((), (1,), (count,)):
            raise ValueError("invalid flex_cpu QNN scale or zero point shape or dtype")
    # Standalone Relay builds have no workload report. Without constant evidence,
    # use the full admissible distance between an int8 value and its zero point.
    bound = terms
    for tensor in (za, zw):
        z = _scalar(tensor)
        if z is not None and not -128 <= z <= 127:
            raise ValueError("int8 zero point is outside its storage range")
        bound *= 255 if z is None else max(128 + z, 127 - z)
    if bound > 2 ** 31 - 1:
        raise ValueError("flex_cpu direct QNN may overflow int32")
    return tuple(None if _scalar(z) == 0 else z for z in (za, zw))


def center(value, zero, channel):
    """Widen before subtracting. A rank-zero Tensor is read with an empty index."""
    wide = value.astype("int32")
    if zero is None:
        return wide
    if not zero.shape:
        return wide - zero[()]
    return wide - zero[0 if get_const_int(zero.shape[0]) == 1 else channel]
