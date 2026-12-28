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
from ...intrin.schema import Kernel, Transform
from ...target.execution import plan_execution
from ..layouts import conv_geometry


@dataclass(frozen=True)
class CRTContraction(_Node):
    """Select one direct or locally gathered contraction in a C/AOT graph.

    kernel, pack_input and non-reference requantize values identify entries in
    the target catalog. Zero launch keeps work on the caller. A scalar control
    can request the row padding and alignment of a vector control explicitly.
    """

    method: str
    launch: int = 0
    kernel: Optional[str] = None
    pack_weights: Optional[bool] = field(default=None, metadata={"omit_none": True})
    requantize: Optional[str] = field(default=None, metadata={"omit_none": True})
    pack_input: Optional[str] = field(default=None, metadata={"omit_none": True})
    alignment: Optional[int] = field(default=None, metadata={"omit_none": True})

    @property
    def lane_epilogue(self):
        return self.requantize not in (None, "reference")

    def _check(self):
        if self.method not in ("direct", "local") or self.launch < 0:
            raise ValueError("use direct or local and a nonnegative launch width")
        for value in (self.kernel, self.pack_input, self.requantize):
            if value is not None and not value.strip():
                raise ValueError("expected a catalog name")
        if (self.pack_input or self.lane_epilogue) and (not self.kernel or self.method != "local"):
            raise ValueError("pack_input and lane transforms require a local contraction kernel")
        if self.pack_weights is not None and (
            self.pack_weights is not True or self.method != "direct" or self.kernel
        ):
            raise ValueError("pack_weights=True is only for direct scalar CRT controls")
        if self.alignment is not None and (
            self.kernel or not 1 <= self.alignment <= 4096 or self.alignment & (self.alignment - 1)
        ):
            raise ValueError("use a power-of-two alignment for scalar CRT controls")


@dataclass(frozen=True)
class Geometry:
    """Immutable physical plan shared by eligibility, constant packing and lowering."""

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
    width: int = 1
    alignment: int = 1
    kernel: Optional[Kernel] = None
    gather: Optional[Transform] = None
    epilogue: Optional[Transform] = None

    @property
    def iterations(self):
        return (
            (self.rows + self.width - 1) // self.width if self.lanes == "positions" else self.rows
        )

    @property
    def weight_shape(self):
        if self.lanes == "channels":
            return (self.outputs // self.width, self.reduction, self.width, 1)
        return self.outputs, self.stride

    @property
    def accumulator_words(self):
        if self.lanes is None:
            return 0
        return self.width + max(0, self.alignment // 4 - 1)

    @property
    def panel_bytes(self):
        return self.private - 4 * self.accumulator_words - self.output_tile

    def summary(self):
        """Stable evidence for each implementation, including its import dependencies."""
        return dict(
            layout=self.packing,
            shape=self.weight_shape,
            reduction=self.reduction,
            rows=self.iterations,
            axis=self.lanes,
            width=self.width,
            alignment=self.alignment,
            panel=self.panel_bytes,
            accumulator=4 * self.accumulator_words,
            scatter=self.output_tile,
            kernel=self.kernel.digest if self.kernel else None,
            gather=self.gather.digest if self.gather else None,
            epilogue=self.epilogue.digest if self.epilogue else None,
        )


def vector_geometry(work, g, method, lanes, width, alignment):
    """Map a KN or KM reduction to storage and disjoint output groups."""
    if width <= 1 or alignment < 1 or alignment & (alignment - 1):
        raise ValueError("invalid lane width or alignment")
    if g.depthwise:
        raise ValueError("depthwise")
    if lanes not in ("channels", "positions"):
        raise ValueError("unsupported broadcast axis")
    if lanes == "channels" and g.outputs % width:
        raise ValueError("channel")
    if method == "direct" and (
        lanes == "positions"
        or g.kh * g.kw != 1
        or (not g.dense and any(work.attributes["padding"]))
    ):
        raise ValueError("local")
    size = g.reduction * (width if lanes == "positions" else 1)
    panel = size + alignment - 1 if method == "local" else 0
    result = replace(
        g,
        stride=g.reduction,
        packing=f"CRT-KN{width}" if lanes == "channels" else "CRT-OK",
        lanes=lanes,
        width=width,
        alignment=alignment,
    )
    private = panel + 4 * result.accumulator_words
    if private >= 2 ** 31 or result.iterations * width >= 2 ** 31:
        raise ValueError("tile exceeds int32 addressing")
    return replace(result, private=private)


def _geometry(work, spec, *, direct=False, granule=None, alignment=None):
    alignment = alignment or spec.alignment or 1
    granule = granule or alignment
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
        raise ValueError("depthwise kernel needs a local channel-wise patch")
    rows = prod(y[:-1])
    if spec.launch > rows:
        raise ValueError("insufficient independent row work for requested tasks")
    k = kh * kw * (1 if dw else x[-1])
    # No signed C accumulation may overflow even on arbitrary int8 operands.
    if k * 128 * 128 > 2 ** 31 - 1:
        raise ValueError("CRT contraction may overflow int32")
    stride = (
        (k + granule - 1) // granule * granule if spec.method == "local" or spec.pack_weights else k
    )
    if stride * y[-1] >= 2 ** 31:
        raise ValueError("packed weights exceed int32 addressing")
    # Local buffers reserve the alignment prefix in the actual TIR allocation.
    scratch = stride + alignment - 1 if spec.method == "local" else 0
    packing = "CRT-OK" if scratch or spec.kernel or spec.pack_weights else None
    return Geometry(
        rows, y[-1], x[-1], kh, kw, dw, dense, k, stride, scratch, packing, alignment=alignment
    )


def check_pool(state, resources, executor, target, config, independent):
    """Only enable preservation in the explicit pinned external CRT configuration."""
    if (
        not independent
        or executor.name != "aot"
        or target.kind.name != "c"
        or state.runtime.mode != "crt"
        or resources.provider != "crt"
        or state.threads != resources.workers
        or state.threads < 1
    ):
        raise ValueError("CRT per_call needs C/AOT, matching CRT workers and a static pool")
    if state.threads > 1 and not (
        state.runtime.threading == "external"
        and state.runtime.affinity
        and len(state.profile.core.cpu_ids or ()) == state.threads
        and resources.pinning
        and dict(resources.topology) == {"all": state.profile.core.cpu_ids}
    ):
        raise ValueError("CRT needs a pinned worker topology matching the declared CPU set")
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


def _stage(state, name, operation, entry):
    from ...intrin.library import machine_matches, validate

    candidates = [s for s in state.profile.catalog.transforms or () if s.id == name]
    if len(candidates) != 1:
        raise ValueError(f"unknown CRT transform {name}")
    stage = candidates[0]
    validate(stage)
    req = stage.requirements
    if (
        stage.operation != operation
        or stage.family not in state.enabled
        or not machine_matches(stage.machine, state)
        or state.kind not in req.kinds
        or state.runtime.mode not in req.runtimes
        or req.workspace
        or req.scope != "global"
        or req.alignment > 1
        or not set(req.extensions) <= set(state.profile.core.isa.extensions)
    ):
        raise ValueError(f"ineligible CRT transform {name}")
    if stage.alignment > entry.leaf.alignment:
        raise ValueError("private buffers cannot satisfy transform alignment")
    return stage


def _transforms(state, work, spec, g, entry):
    if (spec.pack_input or spec.lane_epilogue) and g.lanes != "positions":
        raise ValueError("panel transforms require position lanes")
    if spec.pack_input:
        stage = _stage(state, spec.pack_input, "gather_transpose_i8", entry)
        if not stage.accepts_panel(g.width, g.channels):
            raise ValueError(
                "input packing requires full channel slices and a matching panel stride"
            )
        g = replace(g, gather=stage)
    if spec.lane_epilogue:
        stage = _stage(state, spec.requantize, "requantize_q31_double_i8", entry)
        if not work.quantization or stage.rows != g.width or g.rows % stage.rows:
            raise ValueError(
                f"lane requantization requires full quantized tiles of {stage.rows} positions"
            )
        if g.outputs % stage.columns:
            raise ValueError(f"output transpose requires full tiles of {stage.columns} channels")
        output = stage.columns * stage.rows + g.alignment - 1 if stage.scatter else 0
        g = replace(g, epilogue=stage, private=g.private + output, output_tile=output)
    return g


def contract(state, work, spec):
    """Resolve the actual catalog entry before deriving any physical buffers."""
    from ...intrin.match import target_checks
    from ...intrin.library import orientation

    if state.runtime.mode != "crt" or state.kind != "c":
        raise ValueError("CRT contraction requires C/CRT")
    if spec.launch > state.threads:
        raise ValueError("requested launch exceeds CRT worker capacity")
    if not spec.kernel:
        return _geometry(work, spec, direct=bool(work.quantization)), None
    catalog = getattr(state.profile, "catalog", None)
    entry = catalog.get(spec.kernel) if catalog else None
    if entry is None or entry.family not in state.enabled or list(target_checks(entry, state)):
        raise ValueError(f"ineligible CRT kernel {spec.kernel}")
    axis = orientation(entry)
    op = entry.instruction.op
    leaf = entry.leaf
    granule = leaf.granule if leaf else op.k
    alignment = leaf.alignment if leaf else entry.requirements.alignment
    g = _geometry(work, spec, direct=bool(work.quantization), granule=granule, alignment=alignment)
    g = replace(g, kernel=entry)
    if axis:
        if op.k != g.reduction:
            raise ValueError("broadcast tile requires the exact full logical reduction")
        g = vector_geometry(work, g, spec.method, axis, max(op.m, op.n), alignment)
        if spec.launch > g.iterations:
            raise ValueError("insufficient independent output tiles")
    else:
        span = g.stride if g.private else g.channels
        if span % op.k or (leaf and leaf.extent == "physical" and span != op.k):
            raise ValueError(f"kernel does not cover the physical reduction of {span} channels")
    return _transforms(state, work, spec, g, entry), entry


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
        task.options.get("crt_plan") != g.summary()
        or task.kernel != ref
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
        from ...intrin.packing import pack_weight

        return relay.const(pack_weight(w, g.kernel, capacity=w.nbytes))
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
