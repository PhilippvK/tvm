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

"""Dedicated strategies for -device=flex_cpu on the C and LLVM target kinds."""

from tvm import topi
from tvm.target import get_native_generic_func, override_native_generic_func
from tvm.topi import flex_cpu

from .. import op as _op
from . import generic


def _schedule(attrs, outs, target):
    with target:
        return flex_cpu.schedule(outs)


# A primitive simplified to an identity has no Relay anchor. ScheduleBuilder
# calls the native one-argument GenericFunc directly for this case. Inheriting
# the CPU default here would add an unrequested parallel copy to a CRT graph.
get_native_generic_func("schedule_injective").register(flex_cpu.schedule, ["flex_cpu"])


# Relay builds per-op GenericFuncs from these schedule registrations.
for _schedule_kind in (
    generic.schedule_injective,
    generic.schedule_reduce,
    generic.schedule_concatenate,
    generic.schedule_pool,
    generic.schedule_adaptive_pool,
    generic.schedule_pad,
    generic.schedule_transpose,
):
    _schedule_kind.register("flex_cpu", _schedule)


def _keep_scalar(attrs, inputs, *types):
    # Do not let CPU rules change a contraction to a packed or padded variant.
    return None


for _hook in (
    topi.nn.dense_alter_layout,
    topi.nn.conv2d_alter_layout,
    topi.nn.dense_legalize,
    topi.nn.conv2d_legalize,
):
    _hook.register("flex_cpu", _keep_scalar)


def _single(name, compute):
    strategy = _op.OpStrategy()
    strategy.add_implementation(compute, _schedule, name=name + ".flex_cpu")
    return strategy


def _check_types(inputs, out_type):
    dtypes = {str(t.dtype) for t in (*inputs, out_type)}
    integers = {"int8", "uint8", "int16", "uint16", "int32"}
    if dtypes != {"float32"} and not dtypes.issubset(integers):
        raise ValueError(f"unsupported flex_cpu contraction dtypes {sorted(dtypes)}")


def _compute_dense(attrs, inputs, out_type):
    return [flex_cpu.dense(inputs[0], inputs[1], out_type.dtype)]


@generic.sliding_window_strategy.register("flex_cpu")
def sliding_window_strategy(attrs, inputs, out_type, target):
    """Materialize unblocked windows without a CPU-specific schedule."""
    return _single("sliding_window", generic.wrap_compute_sliding_window())


@generic.softmax_strategy.register("flex_cpu")
def softmax_strategy(attrs, inputs, out_type, target):
    """Use the stable expression and leave its reductions unscheduled."""
    return _single("softmax", generic.wrap_compute_softmax(topi.nn.softmax))


@generic.dense_strategy.register("flex_cpu")
def dense_strategy(attrs, inputs, out_type, target):
    """Use a single unmodified last-axis reduction."""
    _check_types(inputs, out_type)
    return _single("dense", _compute_dense)


def _conv_layouts(attrs):
    return (
        str(attrs.data_layout),
        str(attrs.kernel_layout),
        str(attrs.out_layout or attrs.data_layout),
    )


def _compute_conv2d(attrs, inputs, out_type, *, zero_points=None):
    data_layout, kernel_layout, out_layout = _conv_layouts(attrs)
    return [
        flex_cpu.conv2d(
            *inputs,
            out_type.shape,
            out_type.dtype,
            data_layout=data_layout,
            kernel_layout=kernel_layout,
            out_layout=out_layout,
            groups=int(attrs.groups),
            padding=tuple(attrs.padding),
            strides=tuple(attrs.strides),
            dilation=tuple(attrs.dilation),
            zero_points=zero_points,
        )
    ]


@generic.conv2d_strategy.register("flex_cpu")
def conv2d_strategy(attrs, inputs, out_type, target):
    """Select a direct reduction without modifying logical or physical layouts."""
    _check_types(inputs, out_type)
    variant = flex_cpu.conv2d_variant(*inputs, *_conv_layouts(attrs), int(attrs.groups))
    return _single(variant, _compute_conv2d)


@generic.layout_transform_strategy.register("flex_cpu")
def layout_transform_strategy(attrs, inputs, out_type, target):
    """Only materialize transformations already requested by the graph."""
    return _single("layout_transform", generic.wrap_compute_layout_transform(topi.layout_transform))


@override_native_generic_func("flex_packed_dense_strategy")
def flex_packed_dense_strategy(attrs, inputs, out_type, target):
    """The internal packed form requires its original FLEX target contract."""
    raise ValueError("nn.flex_packed_dense requires -device=flex_cpu")


@flex_packed_dense_strategy.register("flex_cpu")
def packed_dense_strategy(attrs, inputs, out_type, target):
    """Use only the kernel selected before Relay fusion."""
    from tvm.flex.target import resolve
    from tvm.topi.flex_cpu.tensorize import packed_dense, schedule_packed_dense

    state = resolve(target, runtime=str(attrs.runtime_mode))
    entry_id = str(attrs.kernel_id)
    if state.profile.version != 2 or state.profile.catalog.get(entry_id).digest != str(
        attrs.kernel_digest
    ):
        raise ValueError("selected FLEX kernel does not match the target catalog")

    def compute(attrs, inputs, out_type):
        return [packed_dense(*inputs, state, entry_id)]

    def schedule(attrs, outs, target):
        with target:
            return schedule_packed_dense(outs, state)

    strategy = _op.OpStrategy()
    strategy.add_implementation(compute, schedule, name=f"packed_dense.{entry_id}.flex_cpu")
    return strategy


_op.register_strategy("nn.flex_packed_dense", flex_packed_dense_strategy)
