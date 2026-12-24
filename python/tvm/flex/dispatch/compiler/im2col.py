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

"""Internal Relay boundary for signed im2col. Imported only when a patch is requested."""

import numpy as np
import tvm
from tvm import relay
from tvm.relay.op import op as _op
from tvm.target import override_native_generic_func
from tvm.topi.flex_cpu.im2col import geometry, im2col
from tvm.topi.flex_cpu.scalar import schedule

from ..layouts import conv_geometry
from .spatial import zero_point

_OP = "nn.flex_patch_conv2d"


def _relation(args, attrs):
    x, w, correction = args
    if (x.dtype, w.dtype, correction.dtype) != ("int8", "int8", "int32"):
        raise ValueError("im2col requires int8 operands and int32 correction")
    if (
        tuple(map(int, correction.shape)) != (int(attrs["channels"]),)
        or not -128 <= int(attrs["zero"]) <= 127
    ):
        raise ValueError("invalid im2col correction or zero point")
    return relay.TensorType(geometry(attrs, x.shape, w.shape), "int32")


@override_native_generic_func("flex_patch_conv2d_strategy")
def _strategy(attrs, inputs, out_type, target):
    raise ValueError("im2col requires -device=flex_cpu")


@_strategy.register("flex_cpu")
def _flex(attrs, inputs, out_type, target):
    result = _op.OpStrategy()
    result.add_implementation(
        lambda a, xs, y: [im2col(a, *xs)],
        lambda a, outs, t: schedule(outs),
        name="patch_conv2d.flex_cpu",
    )
    return result


_op.register(_OP, "Signed convolution with prepacked weights and initial accumulator")
_op.get(_OP).set_num_inputs(3)
for _name in ("data", "filter", "correction"):
    _op.get(_OP).add_argument(_name, "Tensor", _name)
_op.get(_OP).set_attrs_type_key("DictAttrs")
_op.get(_OP).add_type_rel("FlexPatchConv2D", _relation)
_op.register_pattern(_OP, _op.OpPattern.OUT_ELEMWISE_FUSABLE)
_op.register_stateful(_OP, False)
_op.register_strategy(_OP, _strategy)


def packed(work, weight, spec, zero):
    """Physical B uses [No, Ko, Ni, Ki] even when either axis has a tail."""
    axes = work.attributes["kernel_layout"]
    order = tuple(axes.index(a) for a in "O" + spec.order)
    w = weight.transpose(order)
    n = w.shape[0]
    matrix = w.reshape(n, -1)
    _, (no, ko, ni, ki) = spec.storage(work)
    expanded = np.zeros((no * ni, ko * ki), "int8")
    expanded[:n, : matrix.shape[1]] = matrix
    block = expanded.reshape(no, ni, ko, ki).transpose(0, 2, 1, 3).copy()
    correction = (-zero * matrix.astype("int64").sum(axis=1)).astype("int32")
    return relay.const(block), relay.const(correction)


def make(call, occurrence, work, constants, spec):
    from .materialize import Primitive, _parameter

    if conv_geometry(work).connectivity != "ordinary":
        raise ValueError("im2col requires ordinary convolution")
    if (work.inputs[0].dtype, work.inputs[1].dtype, work.outputs[0].dtype) != (
        "int8",
        "int8",
        "int32",
    ):
        raise ValueError("im2col requires int8 operands and int32 output")
    weight = call.args[1]
    if not isinstance(weight, relay.Constant) or occurrence.weight is None:
        raise ValueError("im2col requires a constant weight")
    zero = zero_point(work)
    a = work.attributes
    key = (
        "im2col",
        occurrence.weight.constant_id,
        a["kernel_layout"],
        spec.order,
        spec.k_block,
        spec.n_block,
        zero,
    )
    if key not in constants:
        constants[key] = packed(work, weight.data.numpy(), spec, zero)
    attrs = tvm.ir.make_node(
        "DictAttrs",
        **{
            k: a[k]
            for k in ("data_layout", "out_layout", "padding", "strides", "dilation", "kernel_size")
        },
        zero=zero,
        order=spec.order,
        channels=work.outputs[0].shape[a["out_layout"].index("C")],
    )
    operands = (call.args[0], *constants[key])
    params = [_parameter(i, v) for i, v in enumerate(operands)]
    node = relay.Call(_op.get(_OP), params, attrs, [], call.span)
    return Primitive(relay.Function(params, node), (0, *constants[key]), "im2col", work.id)
