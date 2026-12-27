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

"""Identify the contraction and validate the metadata that owns its tile."""

from dataclasses import dataclass
import re
from typing import Optional

import tvm
from tvm import tir

from ...intrin.match import target_checks
from ...intrin.schema import Kernel
from ..layouts import conv_geometry


@dataclass(frozen=True)
class Owner:
    name: str
    rows: int
    row_axis: int
    col_axis: int
    kernel: Optional[Kernel]


def annotations(kernel, runtime):
    """Match the complete descriptor emitted by topi.flex_cpu.packed_dense."""
    return {
        "flex.kernel_id": kernel.id,
        "flex.kernel_digest": kernel.digest,
        "flex.instruction": kernel.instruction.digest,
        "flex.family": kernel.family,
        "flex.options": kernel.options.to_json(),
        "flex.runtime": runtime,
    }


def check_kernel(block, kernel, state):
    problems = list(target_checks(kernel, state))
    if problems:
        raise ValueError(f"{kernel.id} is unavailable: {problems[0].detail}")
    expected = annotations(kernel, state.runtime.mode)
    if any(str(block.annotations.get(k, "")) != v for k, v in expected.items()):
        raise ValueError(f"{block.name_hint} metadata disagrees with the frozen kernel")
    op = kernel.instruction.op
    extents = tuple(int(iv.dom.extent) for iv in block.iter_vars)
    if (
        kernel.implementation.provider == "pie_qacc_i8_v1"
        and op.reduction == "initialize"
        and extents[-1:] != (op.k,)
    ):
        raise ValueError(f"{kernel.id} requires the entire reduction")
    layout = kernel.instruction.layout
    if layout.lhs_order == "km":
        if len(extents) != 4 or extents[2] != op.m or extents[3] % op.k:
            raise ValueError(f"{kernel.id} requires complete position tiles")
        groups, n, lanes, k = extents
        shapes = [(groups, k, lanes), (n, k // op.k, 1, op.k), (groups, n, lanes)]
    else:
        if len(extents) != 3 or extents[1] % op.n or extents[2] % op.k:
            raise ValueError(f"{kernel.id} requires complete reduction and column tiles")
        m, n, k = extents
        width = 1 if layout.rhs_order == "kn" else op.k
        shapes = [(m, k), (n // op.n, k // width, op.n, width), (m, n)]
    buffers = [r.buffer for r in (*block.reads, *block.writes)]
    if [tuple(map(int, b.shape)) for b in buffers] != shapes or [b.dtype for b in buffers] != [
        op.lhs,
        op.rhs,
        op.accumulator,
    ]:
        raise ValueError(f"{kernel.id} buffer shapes or storage types changed")
    if any(
        b.scope() != kernel.requirements.scope or b.data_alignment < kernel.requirements.alignment
        for b in buffers
    ):
        raise ValueError(f"{kernel.id} buffer scope or alignment changed")


def _elementwise_owner(mod):
    """Use only the final, plain spatial output of a split QNN epilogue."""
    func = mod["main"]
    output = func.buffer_map[func.params[-1]]
    blocks = []

    def visit(node):
        if (
            isinstance(node, tir.Block)
            and node.name_hint != "root"
            and any(r.buffer.same_as(output) for r in node.writes)
        ):
            blocks.append(node)

    tir.stmt_functor.post_order_visit(func.body, visit)
    if len(blocks) != 1:
        return None
    block = blocks[0]
    axes = block.iter_vars
    if (
        block.init is not None
        or len(axes) not in (2, 4)
        or len(axes) != len(output.shape)
        or any(iv.iter_type != tir.IterVar.DataPar for iv in axes)
    ):
        return None
    row, col = len(axes) - 2, len(axes) - 1
    return Owner(block.name_hint, int(axes[row].dom.extent), row, col, None)


def owner(ex, task):
    """Find a scalar, packed or QNN block in an otherwise unchanged primitive."""
    work = ex.assessment.report.workloads[task.bindings[0].workload]
    mod = ex.tasks[task.id].dispatched[0]
    state = ex.assessment.resolution
    kernel = None
    row, col = 0, 1
    direct = "direct_qnn" in task.options
    if "im2col" in task.options:
        return None
    if work.op not in ("dense", "conv2d", "depthwise_conv2d"):
        if work.op in ("bias_add", "add", "requantize", "clip", "relu") and any(
            t.activation or "fusion" in t.options or "direct_qnn" in t.options
            for t in ex.study.tasks
        ):
            return _elementwise_owner(mod)
        return None
    if task.kernel:
        kernel = state.profile.catalog.get(task.kernel.id)
        if kernel.digest != task.kernel.digest:
            raise ValueError(f"{task.id} kernel digest changed")
        name = "flex_packed_dense"
    elif work.op == "dense":
        name = "flex_qnn_dense" if direct else "flex_dense"
    else:
        layout = task.layout.output if task.layout else work.attributes["out_layout"]
        if layout not in ("NCHW", "NHWC"):
            return None
        row, col = layout.index("H"), layout.index("C")
        facts = conv_geometry(work)
        if facts.connectivity == "ordinary" and facts.pointwise:
            suffix = "pointwise_conv2d"
        elif work.attributes.get("pattern") == "qnn" and any(
            "direct_qnn" in t.options or "fusion" in t.options or t.activation
            for t in ex.study.tasks
        ):
            suffix = (
                "conv2d" if facts.connectivity == "ordinary" else facts.connectivity + "_conv2d"
            )
        else:
            return None
        name = ("flex_qnn_" if direct else "flex_") + suffix
    blocks = []

    def visit(node):
        if isinstance(node, tir.Block) and node.name_hint == name:
            blocks.append(node)

    tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    if len(blocks) != 1:
        if kernel:
            raise ValueError(f"expected exactly one {name} owner")
        return None
    block = blocks[0]
    if name in ("flex_dense", "flex_qnn_dense"):
        # The last two spatial axes are M and N. Preserve all leading batch axes.
        row, col = len(block.iter_vars) - 3, len(block.iter_vars) - 2
        if row < 0:
            return None
    if kernel:
        check_kernel(block, kernel, state)
    return Owner(name, int(block.iter_vars[row].dom.extent), row, col, kernel)


def rebind(sch, block, kernel):
    """Override exactly the provider-specific fields. Keep instruction and ABI fixed."""
    for key, value in (
        ("flex.kernel_id", kernel.id),
        ("flex.kernel_digest", kernel.digest),
        ("flex.options", kernel.options.to_json()),
    ):
        sch.unannotate(block, key)
        sch.annotate(block, key, value)


def compatible_tir(lhs, rhs, a, b):
    if a is None or b is None or a.kernel is None or b.kernel is None:
        return tvm.ir.structural_equal(lhs, rhs)
    if a.name != b.name:
        return False
    # Require the declared mapping in both directions. No masking of other attributes.
    for original, expected, new in ((lhs, rhs, b), (rhs, lhs, a)):
        sch = tir.Schedule(original, seed=1)
        rebind(sch, sch.get_block(new.name), new.kernel)
        if not tvm.ir.structural_equal(sch.mod, expected):
            return False
    return True


def dense_owners(mod, state):
    """Recognize independent, unscheduled dense nests in a standalone TIR module."""
    schedule = tir.Schedule(mod, seed=1)
    owners = []
    loops = []
    blocks = []

    def visit(node):
        if isinstance(node, tir.Block) and node.name_hint != "root":
            blocks.append(node)

    tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    if not blocks:
        raise ValueError("no dense blocks")
    for block in blocks:
        name = block.name_hint
        match = re.fullmatch(r"flex_(packed_)?dense(?:_[0-9]+)?", name)
        if not match or any(b.name == name for b in owners):
            raise ValueError(f"{name} must be a distinct FLEX dense owner")
        axes = tuple(block.iter_vars)
        if (
            len(axes) != 3
            or [iv.iter_type for iv in axes]
            != [tir.IterVar.DataPar, tir.IterVar.DataPar, tir.IterVar.CommReduce]
            or block.init is None
        ):
            raise ValueError(f"{name} requires two spatial axes and one reduction axis")
        nest = [schedule.get(rv) for rv in schedule.get_loops(schedule.get_block(name))]
        if len(nest) != 3 or any(loop.same_as(old) for old in loops for loop in nest):
            raise ValueError(f"{name} requires an independent loop nest")
        for loop, iv in zip(nest, axes):
            if (
                loop.kind != tir.ForKind.SERIAL
                or not isinstance(loop.extent, tir.IntImm)
                or not tvm.ir.structural_equal(loop.extent, iv.dom.extent)
                or not tvm.ir.structural_equal(loop.min, iv.dom.min)
                or int(loop.extent) <= 0
                or loop.annotations
            ):
                raise ValueError(f"{name} has a scheduled or dynamic loop")
            loops.append(loop)
        kernel = None
        if match[1]:
            entry = str(block.annotations.get("flex.kernel_id", ""))
            if not entry or state.profile.catalog is None:
                raise ValueError(f"{name} has no declared provider")
            kernel = state.profile.catalog.get(entry)
            check_kernel(block, kernel, state)
        elif any(str(key).startswith("flex.") for key in block.annotations):
            raise ValueError(f"{name} has unexpected FLEX metadata")
        owners.append(Owner(name, int(axes[0].dom.extent), 0, 1, kernel))
    return tuple(owners)
