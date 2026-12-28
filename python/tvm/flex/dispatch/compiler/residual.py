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

"""Fixed C/CRT fusion for the signed TFLite ADD expansion.

A skip branch may be visited before its sibling's convolution. Describe the
join by data edges. Bind it at the final clip after both inputs are available.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod
from typing import Optional, Tuple

import numpy as np
import tvm
from tvm import relay, tir

from ..._schema import _Node
from ...target.execution import plan_execution
from ...workload import Edge
from ...workload.weights import constant_id


@dataclass(frozen=True)
class CRTResidual(_Node):
    """Fixed signed residual. Zero keeps the traversal on the caller."""

    launch: int = 0

    def _check(self):
        if self.launch not in (0, 2):
            raise ValueError("residual launch must be zero or two")


@dataclass(frozen=True)
class ResidualArithmetic:
    """Matched TIR constants in lhs, rhs, output order, with the final signed clip."""

    multipliers: Tuple[int, int, int]
    shifts: Tuple[int, int, int]
    zero_points: Tuple[int, int, int]
    left_shift: int
    clip: Tuple[int, int]


@dataclass(frozen=True)
class ResidualReceipt(_Node):
    """Original operand order, quantization and placement of a closed join."""

    shape: Tuple[int, ...]
    zero_points: Tuple[int, ...]
    scales: Tuple[float, ...]
    clip: Tuple[int, ...]
    left_shift: int
    intermediate_scale: float
    launch: int
    cpu_ids: Optional[Tuple[int, ...]]
    scratch_bytes: int

    def _check(self):
        CRTResidual(self.launch)
        if (
            len(self.zero_points) != 3
            or len(self.scales) != 3
            or len(self.clip) != 2
            or any(not -128 <= z <= 127 for z in self.zero_points)
            or not -128 <= self.clip[0] <= self.clip[1] <= 127
            or self.left_shift != 20
            or self.scratch_bytes != 0
            or not self.shape
            or min(self.shape) < 1
            or any(s <= 0 for s in self.scales)
            or self.intermediate_scale != 2 * max(self.scales[:2])
            or (self.launch and self.cpu_ids != (0, 1))
            or (not self.launch and self.cpu_ids not in (None, (0,)))
        ):
            raise ValueError("invalid residual receipt")


@lru_cache(maxsize=1)
def _offsets():
    # The report deliberately fingerprints scalar constants. Only the finite
    # alphabet of signed zero points and the fixed left multiplier are legal.
    return {constant_id(np.array(n, "int32")): n for n in (*range(-128, 128), 1 << 20)}


def _require(ok):
    if not ok:
        raise ValueError("unsupported signed CRT residual")


def _match(report, calls, tail):
    from .fusion import _exclusive

    def work(c):
        return report.workloads[c.workload_id]

    def predecessor(c, index, op):
        _require(len(c.arguments) > index)
        edge = c.arguments[index]
        node = calls.get(edge.source)
        _require(node is not None and edge.port == 0 and node.operator == op)
        _require(_exclusive(report, node, c) == index)
        return node

    def requantize(c, dtype):
        w = work(c)
        _require(len(w.quantization) == 2)
        src, dst = w.quantization
        _require(
            w.attributes.get("tflite_double_rounding") is True
            and w.attributes.get("rounding") == "UPWARD"
            and w.attributes.get("compute_dtype") == "int64"
            and src.zero_point == (0,)
            and src.dtype == "int32"
            and dst.dtype == dtype
            and len(src.scale) == len(dst.scale) == len(dst.zero_point) == 1
            and src.axis is None
            and dst.axis is None
            and 2.0 ** -31 <= src.scale[0] / dst.scale[0] < 1
        )
        return src.scale[0], dst.scale[0], dst.zero_point[0]

    output = work(tail).outputs[0]
    shape = output.shape
    _require(output.dtype == "int8" and shape and 0 < prod(shape) < 2 ** 31)
    final = predecessor(tail, 0, "qnn.requantize")
    add = predecessor(final, 0, "add")
    src, dst, zp = requantize(final, "int8")
    scales, zeros, members = [], [], [tail, final, add]
    for slot in (0, 1):
        rq = predecessor(add, slot, "qnn.requantize")
        mul = predecessor(rq, 0, "multiply")
        sub = predecessor(mul, 0, "subtract")
        cast = predecessor(sub, 0, "cast")
        _require(work(cast).inputs[0].dtype == "int8" and work(cast).inputs[0].shape == shape)
        _require(cast.arguments[0].source not in report.constants)
        _require(_offsets().get(mul.arguments[1].source) == 1 << 20)
        zero = _offsets().get(sub.arguments[1].source)
        _require(zero is not None and -128 <= zero <= 127)
        scale, common, mid_zero = requantize(rq, "int32")
        _require(mid_zero == 0 and common == src * (1 << 20))
        scales.append(scale)
        zeros.append(zero)
        members.extend((rq, mul, sub, cast))
    _require(common == 2 * max(scales))
    # The worst input to either requantize has magnitude 255 * 2**20.
    # Both multipliers are <= 1/2, so the sum and final offset fit INT32.
    for node in members:
        w = work(node)
        dtype = "int8" if node in (tail, final) else "int32"
        _require(w.supported and w.outputs[0].shape == shape and w.outputs[0].dtype == dtype)
    bounds = tuple(work(tail).attributes[k] for k in ("a_min", "a_max"))
    _require(all(int(v) == v for v in bounds) and -128 <= bounds[0] <= bounds[1] <= 127)
    ids = {c.id for c in members}
    _require(len(ids) == 11)
    info = dict(
        kind="signed_residual",
        double_rounding=True,
        shape=shape,
        left_shift=20,
        scales=(*scales, dst),
        zero_points=(*zeros, zp),
        intermediate_scale=common,
        clip=tuple(map(int, bounds)),
    )
    return tuple(name for name in calls if name in ids), info


def regions(report):
    """Find only closed joins. A side output, broadcast or dynamic scalar retains the default."""
    if not report.tflite_double_rounding:
        return
    calls = {c.id: c for c in report.occurrences}
    for tail in report.occurrences:
        if tail.operator == "clip":
            try:
                yield _match(report, calls, tail)
            except ValueError:
                continue


def crt_residual_menu(report, *, launches=(0, 2)):
    """Offer an independent fixed choice at the earliest cast of each supported join."""
    from .choices import Implementation

    launches = tuple(launches)
    choices = tuple(Implementation(residual=CRTResidual(n)) for n in launches)
    if not choices or len(set(launches)) != len(choices):
        raise ValueError("supply unique residual launches")
    return {
        names[0]: tuple(opt for opt in choices if opt.residual.launch <= prod(info["shape"]))
        for names, info in regions(report)
        if min(launches) <= prod(info["shape"])
    }


def bind(state, resources, spec):
    return plan_execution(
        state,
        threads=max(1, spec.launch),
        topology=resources.topology or None,
        pinning_supported=resources.pinning,
    )


def receipt(task):
    if "crt_residual" not in task.options:
        return None
    data = dict(task.options["fusion"])
    del data["kind"], data["double_rounding"]
    return ResidualReceipt(
        **data,
        **task.options["crt_residual"],
        cpu_ids=task.execution.cpu_ids,
        scratch_bytes=task.scratch_bytes,
    )


def validate(assessment, resources, step, task):
    """Check original edges, scalar constants and the CRT contract again at replay."""
    spec = CRTResidual(**task.options["crt_residual"])
    matches = [info for ids, info in regions(assessment.report) if ids == step.calls]
    if (
        len(matches) != 1
        or matches[0] != task.options.get("fusion")
        or task.execution != bind(assessment.resolution, resources, spec)
        or task.use_meta_schedule
        or task.schedule != "fixed"
        or not task.canonicalize
        or task.kernel
        or task.packing
        or task.private_bytes
        or task.scratch_bytes
        or task.layout
        or task.activation
        or step.count != 1
        or any(
            task.options.get(k) is not True
            for k in (
                "tir.tflite_double_rounding",
                "tir.aot_preserve_parallel_for",
                "tir.aot_require_parallel_num_tasks",
            )
        )
        or prod(matches[0]["shape"]) < spec.launch
    ):
        raise ValueError("stale signed CRT residual")
    receipt(task)


def compose(pieces, calls, info, occurrences):
    """Bind the existing legalized per-op scalar expressions without changing rounding."""
    values = {}
    params, operands = [], []
    for part, call, node in zip(pieces, calls, occurrences):
        env = {}
        for param, index in zip(part.function.params, part.arguments):
            value = call.args[index] if isinstance(index, int) else index
            if isinstance(value, relay.Constant):
                env[param] = value
            elif node.operator == "cast":
                params.append(param)
                operands.append(node.arguments[index])
            else:
                env[param] = values[node.arguments[index]]
        values[Edge(node.id)] = relay.bind(part.function.body, env)
    _require(len(params) == 2)
    fn = relay.Function(params, values[Edge(occurrences[-1].id)]).with_attr("Primitive", 1)
    mod = relay.transform.InferType()(tvm.IRModule({"main": fn}))
    mod = relay.transform.InferType()(relay.transform.SimplifyExpr()(mod))
    return replace(pieces[0], function=mod["main"], arguments=tuple(operands), fusion=info)


def inline_join(sch):
    """Share the exact fused expression between fixed and native schedules."""
    blocks = list(sch.get_child_blocks(sch.get_block("root")))
    for block in blocks[:-1]:
        sch.compute_inline(block)
    return blocks[-1]


def distribute(sch, loops, launch):
    """Divide whole elements or tiles into disjoint slices on the CRT."""
    flat = sch.fuse(*loops) if len(loops) > 1 else loops[0]
    if launch:
        sch.parallel(flat)
        sch.annotate(flat, "tir.parallel_num_tasks", launch)
    return flat


def lower(ex, task, original):
    """One linear output loop. The CRT divides even odd lengths into disjoint slices."""
    if not ex.config.get("tir.tflite_double_rounding"):
        raise ValueError("stale residual rounding policy")
    spec = receipt(task)
    sch = tir.Schedule(original)
    flat = distribute(sch, sch.get_loops(inline_join(sch)), spec.launch)
    _require(int(sch.get(flat).extent) == prod(spec.shape))
    return sch.mod
