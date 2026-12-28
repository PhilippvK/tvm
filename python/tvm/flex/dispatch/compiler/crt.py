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

"""Static CRT contractions, fixed worker contracts and offline constant layout."""

from dataclasses import dataclass, field, replace
from math import prod
from typing import Optional

from ..._schema import _Node
from ...target.execution import plan_execution
from ..layouts import conv_geometry


@dataclass(frozen=True)
class CRTContraction(_Node):
    """An independent C/AOT implementation. Zero means no parallel launch.

    Direct dots traverse contiguous input channels without copying the input.
    Local dots gather one row (one channel of taps for depthwise) per worker.
    A QACC kernel instead keeps a full 16-lane accumulator. The channel
    mapping consumes offline K-by-16 weights, the position mapping gathers
    K-by-16 input panels and reuses a complete output-major weight row.
    An omitted kernel selects scalar C with the same access pattern.
    For a matched direct scalar control, pack_weights=True requests the
    same padded output-major rows as local and PIE kernels, without a patch.
    Fused QNN uses high-word rescaling when provably exact. Set requantize
    to "reference" to keep the extracted arithmetic for a control.
    "hoisted" and "pie_vector" require an exact double-rounding proof
    and complete tiles of 16 positions sharing channel parameters.
    pack_input="pie_zip" transposes eight positions by sixteen channels
    with a checked scalar fallback for unaligned buffers.
    """

    method: str
    launch: int = 0
    kernel: Optional[str] = None
    pack_weights: Optional[bool] = field(default=None, metadata={"omit_none": True})
    requantize: Optional[str] = field(default=None, metadata={"omit_none": True})
    pack_input: Optional[str] = field(default=None, metadata={"omit_none": True})

    @property
    def lane_epilogue(self):
        return self.requantize in ("hoisted", "pie_vector")

    def _check(self):
        if self.pack_input is not None and (
            self.pack_input != "pie_zip" or self.method != "local" or not self.kernel
        ):
            raise ValueError("pack_input requires pie_zip and a local QACC kernel")
        if self.lane_epilogue:
            if not self.kernel or self.method != "local":
                raise ValueError("lane requantization requires a local QACC kernel")
        elif self.requantize not in (None, "reference"):
            raise ValueError("use automatic requantization or request reference")
        if self.method not in ("direct", "local") or self.launch not in (0, 1, 2):
            raise ValueError("use direct or local and caller (0), one or two tasks")
        if self.kernel is not None and not self.kernel.strip():
            raise ValueError("expected a kernel name")
        if self.pack_weights is not None and (
            self.pack_weights is not True or self.method != "direct" or self.kernel
        ):
            raise ValueError("pack_weights=True is only for direct scalar CRT controls")


@dataclass(frozen=True)
class Geometry:
    rows: int
    outputs: int
    channels: int
    kh: int
    kw: int
    depthwise: int
    dense: bool
    reduction: int
    stride: int
    private: int
    packing: Optional[str]
    lanes: Optional[str] = None
    output_tile: int = 0

    @property
    def iterations(self):
        return (self.rows + 15) // 16 if self.lanes == "positions" else self.rows

    @property
    def weight_shape(self):
        if self.lanes == "channels":
            return (self.outputs // 16, self.reduction, 16, 1)
        return self.outputs, self.stride


# Sixteen word accumulators plus room to advance to a 16-byte boundary.
ACC_WORDS = 16 + 3


def qacc_geometry(work, g, method, lanes):
    """Return a physical geometry or a portable menu exclusion reason."""
    if g.depthwise:
        return None, "depthwise"
    if lanes == "channels" and g.outputs % 16:
        return None, "channel"
    if method == "direct" and (
        lanes == "positions"
        or g.kh * g.kw != 1
        or (not g.dense and any(work.attributes["padding"]))
    ):
        return None, "local"
    size = g.reduction * (16 if lanes == "positions" else 1)
    panel = size + 15 if method == "local" else 0
    return (
        replace(
            g,
            stride=g.reduction,
            private=panel + 4 * ACC_WORDS,
            packing="CRT-KN16" if lanes == "channels" else "CRT-OK",
            lanes=lanes,
        ),
        None,
    )


def _geometry(work, spec, *, direct=False):
    if direct:
        from .qnn import contract as qnn_contract

        if qnn_contract(work, True)["correction"] == "centered":
            raise ValueError("CRT direct QNN requires symmetric weights")
    if (
        (not direct and (len(work.inputs) != 2 or work.quantization))
        or work.op not in ("dense", "conv2d", "depthwise_conv2d")
        or (work.inputs[0].dtype, work.inputs[1].dtype, work.outputs[0].dtype)
        != ("int8", "int8", "int32")
    ):
        raise ValueError(
            "CRT contractions require signed int8 dense or convolution and int32 output"
        )
    x, y = work.inputs[0].shape, work.outputs[0].shape
    if (
        not all(type(v) is int and v > 0 for v in x + y)
        or max(prod(x), prod(y), prod(work.inputs[1].shape)) >= 2 ** 31
    ):
        raise ValueError("CRT requires positive static shapes and int32 offsets")
    dense = work.op == "dense"
    kh = kw = 1
    dw = 0
    if dense:
        if len(x) != 2 or len(y) != 2 or work.inputs[1].shape != (y[-1], x[-1]):
            raise ValueError("expected rank two dense with contiguous NK weights")
    else:
        a = work.attributes
        if a["data_layout"] != "NHWC" or a["out_layout"] != "NHWC":
            raise ValueError("CRT convolution requires NHWC input and output")
        geom = conv_geometry(work)
        if geom.connectivity == "grouped":
            raise ValueError("grouped convolution requires a separate channel contract")
        if geom.connectivity == "depthwise":
            dw = geom.multiplier
        kh, kw = a["kernel_size"]
    if dw and spec.method == "direct" and spec.kernel:
        raise ValueError("depthwise PIE needs a local channel-wise patch")
    rows = prod(y[:-1])
    if spec.launch > rows:
        raise ValueError("insufficient independent row work for requested tasks")
    k = kh * kw * (1 if dw else x[-1])
    # No signed C accumulation may overflow even on arbitrary int8 operands.
    if k * 128 * 128 > 2 ** 31 - 1:
        raise ValueError("CRT contraction may overflow int32")
    stride = (k + 15) // 16 * 16 if spec.method == "local" or spec.pack_weights else k
    if stride * y[-1] >= 2 ** 31:
        raise ValueError("packed weights exceed int32 addressing")
    # Local buffers reserve the alignment prefix in the actual TIR allocation.
    scratch = stride + 15 if spec.method == "local" else 0
    packing = "CRT-OK" if scratch or spec.kernel or spec.pack_weights else None
    return Geometry(rows, y[-1], x[-1], kh, kw, dw, dense, k, stride, scratch, packing)


def check_pool(state, resources, executor, target, config, independent):
    """Only enable preservation in the explicit pinned external CRT configuration."""
    if (
        not independent
        or executor.name != "aot"
        or target.kind.name != "c"
        or state.runtime.mode != "crt"
        or resources.provider != "crt"
        or state.threads != resources.workers
        or state.threads not in (1, 2)
    ):
        raise ValueError("CRT per_call needs C/AOT, matching CRT workers and a static pool")
    if state.threads == 2 and not (
        state.runtime.threading == "external"
        and state.runtime.affinity
        and state.profile.core.cpu_ids == (0, 1)
        and resources.pinning
        and dict(resources.topology) == {"all": (0, 1)}
    ):
        raise ValueError("CRT pair needs a pinned caller/helper topology on CPUs 0 and 1")
    if state.threads == 1 and (resources.topology or resources.pinning):
        raise ValueError("single-worker CRT profile requires no explicit topology")
    config["tir.aot_preserve_parallel_for"] = True
    # Older C backends silently ignore per-loop widths. Requiring a known
    # option also prevents loading these deployments against an old library.
    config["tir.aot_require_parallel_num_tasks"] = True


def stack_threshold(report, specs, resources, state):
    """Set the AOT stack threshold from actual rows, never from total RAM."""
    calls = {call.id: report.workloads[call.workload_id] for call in report.occurrences}
    threshold = 1024
    for region, alternatives in specs:
        for alt in alternatives:
            for name, impl in zip(region.calls, alt.implementations):
                if impl.crt:
                    if bool(calls[name].quantization) != bool(impl.qnn):
                        raise ValueError(
                            "choose direct QNN explicitly for quantized CRT contractions"
                        )
                    g, _ = contract(state, calls[name], impl.crt)
                    if g.private * max(1, impl.crt.launch) > resources.scratch_bytes:
                        raise ValueError("insufficient CRT scratch for all private rows")
                    threshold = max(threshold, g.private + 1)
    return threshold


def contract(state, work, spec):
    g = _geometry(work, spec, direct=bool(work.quantization))
    if state.runtime.mode != "crt" or state.kind != "c":
        raise ValueError("CRT contraction requires C/CRT")
    if not spec.kernel:
        return g, None
    from ...intrin.match import implementation_checks, target_checks
    from ...intrin.pie import PROVIDERS

    catalog = getattr(state.profile, "catalog", None)
    try:
        entry = catalog.get(spec.kernel) if catalog else None
    except KeyError as err:
        raise ValueError(f"unknown CRT kernel {spec.kernel}") from err
    if (
        entry is None
        or entry.family not in state.enabled
        or entry.implementation.provider not in PROVIDERS
        or list(implementation_checks(entry))
        or list(target_checks(entry, state))
    ):
        raise ValueError(f"ineligible CRT kernel {spec.kernel}")
    qacc = entry.implementation.provider == "pie_qacc_i8_v1"
    if spec.lane_epilogue and (
        not qacc or entry.instruction.op.m != 16 or not work.quantization or g.rows % 16
    ):
        raise ValueError("lane requantization needs QNN QACC tiles of 16 positions")
    if spec.pack_input and (not qacc or entry.instruction.op.m != 16 or g.channels % 16):
        raise ValueError("PIE packing requires 16-position QACC and full 16-channel slices")
    if qacc:
        op = entry.instruction.op
        if op.k != g.reduction:
            raise ValueError("QACC requires the exact full logical reduction")
        lanes = "positions" if op.m == 16 else "channels"
        g, reason = qacc_geometry(work, g, spec.method, lanes)
        if reason:
            raise ValueError(f"ineligible QACC geometry ({reason})")
        if spec.launch > g.iterations:
            raise ValueError("insufficient independent QACC tiles")
        if spec.requantize == "pie_vector":
            if g.outputs % 8:
                raise ValueError("PIE output transpose needs full tiles of 8 channels")
            output_tile = 8 * 16 + 15
            g = replace(g, private=g.private + output_tile, output_tile=output_tile)
        return g, entry
    if not g.private and g.channels % 16:
        raise ValueError("direct PIE requires a 16-byte channel stride, use local for tails")
    span = g.stride if g.private else g.channels
    tile = entry.instruction.op.k
    if span % tile or (tile != 16 and tile != span):
        raise ValueError(f"kernel does not cover the physical reduction of {span}")
    return g, entry


def bind(state, resources, work, spec):
    g, entry = contract(state, work, spec)
    execution = plan_execution(
        state,
        threads=max(1, spec.launch),
        family=entry.family if entry else None,
        topology=resources.topology or None,
        pinning_supported=resources.pinning,
    )
    if g.private * execution.threads > resources.scratch_bytes:
        raise ValueError("insufficient CRT scratch for all private rows")
    return execution, g.private


def validate(state, resources, task, work):
    """Re-establish all compiler, resource, tile and kernel contracts before replay."""
    from ..model import KernelRef

    spec = CRTContraction(**task.options["crt"])
    g, entry = contract(state, work, spec)
    plan, private = bind(state, resources, work, spec)
    ref = KernelRef(entry.id, entry.digest, entry.implementation.provider) if entry else None
    if (
        task.kernel != ref
        or plan != task.execution
        or task.private_bytes != private
        or task.packing != g.packing
        or task.scratch_bytes
        or task.use_meta_schedule
        or task.schedule != "fixed"
        or task.layout
        or task.activation
        or bool(work.quantization) != ("direct_qnn" in task.options)
        or task.canonicalize == bool(work.quantization)
        or task.options.get("tir.aot_preserve_parallel_for") is not True
        or task.options.get("tir.aot_require_parallel_num_tasks") is not True
        or task.options.get("tir.max_stack_alloca", 0) <= private
    ):
        raise ValueError("stale CRT execution, storage or kernel")
    return spec, g, entry


def _axes(work, g):
    if g.dense:
        return (0, 1)
    original = work.attributes["kernel_layout"]
    return tuple(original.index(axis) for axis in ("OIHW" if g.depthwise else "OHWI"))


def packed(work, g, original):
    import numpy as np
    from tvm import relay

    w = original.transpose(_axes(work, g)).reshape(g.outputs, g.reduction)
    if g.lanes == "channels":
        from ...intrin import pie
        from ...intrin.packing import pack_weight

        return relay.const(pack_weight(w, pie.qacc(g.reduction, "channels"), capacity=w.nbytes))
    result = np.zeros((g.outputs, g.stride), dtype="int8")
    result[:, : g.reduction] = w
    return relay.const(result)


def make(call, occurrence, work, constants, spec, state):
    """Keep the original Relay operator on a logical view of the offline weight.

    The checked TIR implementation reads physical rows directly. Extraction
    uses the inverse view to keep the reference computation executable.
    """
    from tvm import relay
    from .materialize import Primitive, _parameter

    g, _ = contract(state, work, spec)
    original = call.args[1]
    if occurrence.weight is None or not isinstance(original, relay.Constant):
        raise ValueError("CRT contraction requires a constant weight")
    x = _parameter(0, call.args[0])
    if g.packing:
        axes = _axes(work, g)
        key = ("crt", occurrence.weight.constant_id, axes, g.packing, g.weight_shape)
        if key not in constants:
            constants[key] = packed(work, g, original.data.numpy())
        arg = constants[key]
        weight = view = _parameter(1, arg)
        if g.lanes == "channels":
            view = relay.transpose(view, axes=(0, 2, 1, 3))
            view = relay.reshape(view, (g.outputs, g.reduction))
        if g.stride > g.reduction:
            view = relay.strided_slice(view, begin=[0, 0], end=[g.outputs, g.reduction])
        if not g.dense:
            shape = work.inputs[1].shape
            view = relay.reshape(view, tuple(shape[i] for i in axes))
            view = relay.transpose(view, axes=tuple(axes.index(i) for i in range(4)))
    else:
        weight = view = _parameter(1, original)
        arg = 1
    params, args = [x, weight], [0, arg]
    direct, compensation = None, None
    if work.quantization:
        from .qnn import raw_reduction, checked_bias

        metadata = list(call.args)[2:]
        if not all(isinstance(v, relay.Constant) for v in metadata):
            raise ValueError("direct QNN requires constant quantization parameters")
        expr, direct, offset = raw_reduction(call, work, [x, view], metadata)
        if offset is not None:
            compensation = len(params)
            args.append(relay.const(checked_bias(offset)))
            params.append(_parameter(compensation, args[-1]))
            expr = relay.nn.bias_add(expr, params[-1], axis=direct["axis"])
    else:
        expr = relay.Call(call.op, [x, view], call.attrs, call.type_args, call.span)
    return Primitive(
        relay.Function(params, expr),
        tuple(args),
        g.packing,
        work.id,
        direct,
        compensation=compensation,
    )


def build_crt_candidate(
    extraction, tasks, *, mod_name="default", schedules=None, residual_providers=None
):
    """Build a dispatched path, optionally replaying native CRT schedules.

    Repeat a fused task ID for every original call it covers. When supplied,
    schedules maps the first source call of every selected CRT contraction to
    its CRTSchedule. Closed joins optionally select a ResidualSchedule using
    the same trusted residual_providers mapping as crt_residual_space.
    Omitted joins retain their scalar lowering. Fixed controls omit schedules.
    """
    from .fixed import build_candidate

    if (
        not extraction.independent
        or extraction.deployment is not None
        or not any(
            "crt" in t.options or "crt_residual" in t.options for t in extraction.study.tasks
        )
    ):
        raise ValueError("expected independent CRT contractions or residuals")
    if residual_providers is not None and schedules is None:
        raise ValueError("residual providers require explicit schedule replay")
    return build_candidate(
        extraction,
        tasks,
        "graph.crt",
        mod_name,
        crt_schedules=schedules,
        residual_providers=residual_providers,
    )
