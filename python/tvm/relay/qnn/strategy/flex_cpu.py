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

"""Unscheduled signed QNN reductions for the FLEX CPU device."""

from tvm.topi import flex_cpu
from tvm.topi.flex_cpu.qnn import parameters
from tvm.topi.utils import get_const_int
from ...op.strategy.flex_cpu import _compute_conv2d, _conv_layouts, _single
from .generic import qnn_dense_strategy, qnn_conv2d_strategy


def _dense(attrs, inputs, out_type):
    data, weight = inputs[:2]
    if (
        len(data.shape) != 2
        or len(weight.shape) != 2
        or get_const_int(data.shape[1]) != get_const_int(weight.shape[1])
    ):
        raise ValueError("flex_cpu direct qnn.dense requires matching 2D operands")
    points = parameters(
        inputs, out_type, get_const_int(weight.shape[0]), get_const_int(weight.shape[1])
    )
    return [flex_cpu.dense(data, weight, out_type.dtype, zero_points=points)]


@qnn_dense_strategy.register("flex_cpu")
def dense_strategy(attrs, inputs, out_type, target):
    """Keep the original signed reduction and do not infer a fused output policy."""
    return _single("qnn_dense", _dense)


def _conv2d(attrs, inputs, out_type):
    data, weight = inputs[:2]
    dl, kl, ol = _conv_layouts(attrs)
    flex_cpu.conv2d_variant(data, weight, dl, kl, ol, int(attrs.groups))
    channels = get_const_int(out_type.shape[ol.index("C")])
    groups = int(attrs.groups)
    if groups < 1:
        raise ValueError("invalid direct QNN convolution groups")
    k = get_const_int(data.shape[dl.index("C")]) // groups
    for axis in "HW":
        k *= get_const_int(weight.shape[kl.index(axis)])
    points = parameters(inputs, out_type, channels, k)
    return _compute_conv2d(attrs, inputs[:2], out_type, zero_points=points)


@qnn_conv2d_strategy.register("flex_cpu")
def conv2d_strategy(attrs, inputs, out_type, target):
    """Use one unblocked grouped, ordinary or depthwise reduction."""
    return _single("qnn_conv2d", _conv2d)
