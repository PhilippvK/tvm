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

"""Source identity, physical layouts and patch geometry for one spatial invocation."""

from dataclasses import dataclass
from math import prod
from typing import Optional, Tuple

from ..._schema import _Node
from ...target import ExecutionPlan
from ..layouts import ConvGeometry, conv_geometry, conv_layout
from ..model import VERSION, ConvLayout, KernelRef, _Document


@dataclass(frozen=True)
class PatchPanel(_Node):
    """Call-specific HWI or IHW gather and one native contraction from the profile.

    Local mode gathers one private M tile at a time. Global mode materializes
    all the patches in parallel for a full-K panel. Partial updates require
    a local tile. Output is NHWC.
    """

    kernel: str
    mode: str = "local"
    order: str = "HWI"
    layout: Optional[ConvLayout] = None

    def _check(self):
        if (
            not self.kernel
            or self.mode not in ("global", "local")
            or self.order not in ("HWI", "IHW")
        ):
            raise ValueError("invalid patch panel")
        if self.layout and (
            self.layout.data not in ("NHWC", "NCHW") or self.layout.output != "NHWC"
        ):
            raise ValueError("panel patches require an NHWC output")


@dataclass(frozen=True)
class Im2Col(_Node):
    """Gather all M rows, or one private tile. K axes are listed outermost first."""

    mode: str
    rows: int = 0
    order: str = "HWI"
    k_block: int = 1
    n_block: int = 1
    workers: int = 1

    def _check(self):
        if self.mode not in ("global", "local"):
            raise ValueError("im2col requires global or local storage")
        if self.rows < 0 or bool(self.rows) != (self.mode == "local"):
            raise ValueError("only local im2col requires a positive row tile")
        if self.workers < 1 or (self.mode == "global" and self.workers != 1):
            raise ValueError("positive worker count required, only local patches can use a pool")
        if self.order not in ("HWI", "IHW") or min(self.k_block, self.n_block) < 1:
            raise ValueError("invalid im2col reduction order or block")

    def storage(self, work):
        """Unpacked patch matrix and the offline [No, Ko, Ni, Ki] constant."""
        y = work.outputs[0]
        n = y.shape[y.axes.index("C")]
        m = prod(y.shape) // n
        k = prod(work.inputs[1].shape) // n
        kb, nb = self.k_block, self.n_block
        shape = ((n + nb - 1) // nb, (k + kb - 1) // kb, nb, kb)
        if self.rows > m:
            raise ValueError("local im2col tile exceeds output positions")
        if self.rows and self.workers > (m + self.rows - 1) // self.rows:
            raise ValueError("more workers than spatial tiles")
        return (m, shape[1] * kb), shape

    def scratch(self, work):
        m, k = self.storage(work)[0]
        return (m * k, 0) if not self.rows else (0, self.rows * k)


def source_layout(work):
    a = work.attributes
    return conv_layout(work, a["data_layout"], a["kernel_layout"], a["out_layout"])


def zero_point(work):
    """Only symmetric signed weights and one activation zero point are supported."""
    if not work.quantization:
        return 0
    terms = {q.index: q for q in work.quantization}
    if set(terms) != {0, 1} or not terms[1].zero_point or any(terms[1].zero_point):
        raise ValueError("im2col needs symmetric weights with a known zero point")
    zp = terms[0].zero_point
    if not zp or len(zp) != 1:
        raise ValueError("im2col needs one known activation zero point")
    return zp[0]


@dataclass(frozen=True)
class SpatialBinding(_Document):
    """The logical call is distinct from a possibly shared physical task."""

    call: str
    variant: str
    workload: str
    weight: Optional[str]
    geometry: ConvGeometry
    source: ConvLayout
    layout: ConvLayout
    algorithm: str
    im2col: Optional[Im2Col]
    input_zero: Optional[int]
    packed_shape: Tuple[int, ...]
    scratch_bytes: int
    private_bytes: int
    task: str
    execution: ExecutionPlan
    kernel: Optional[KernelRef]
    version: int = VERSION


def spatial_binding(ex, variant, call):
    """Describe a preserved convolution using its original, pre-folding source ID."""
    live = ex.source.preserved.get(call)
    step = next(
        (s for v in ex.study.variants if v.id == variant for s in v.steps if live in s.calls), None
    )
    if step is None:
        raise ValueError(f"{variant} does not cover {call}")
    occ = next(c for c in ex.assessment.report.occurrences if c.id == live)
    work = ex.assessment.report.workloads[occ.workload_id]
    task = next(t for t in ex.study.tasks if t.id == step.task)
    source = source_layout(work)
    spec = Im2Col(**task.options["im2col"]) if "im2col" in task.options else None
    shape = ()
    if task.packing:
        weight = ex._primitives[variant, live].arguments[1]
        shape = tuple(map(int, weight.data.shape))
    zero = next((q.zero_point for q in work.quantization if q.index == 0), (0,))
    return SpatialBinding(
        call,
        variant,
        work.id,
        occ.weight.constant_id if occ.weight else None,
        conv_geometry(work),
        source,
        task.layout or source,
        task.options["crt"]["method"]
        if "crt" in task.options
        else (spec.mode if spec else "kernel" if task.kernel else "direct"),
        spec,
        zero[0] if zero and len(zero) == 1 else None,
        shape,
        task.scratch_bytes,
        task.private_bytes,
        task.id,
        task.execution,
        task.kernel,
    )


def patch_schedule(ex, task):
    from tvm import tir

    if "im2col" not in task.options:
        raise ValueError("expected an im2col task")
    spec = Im2Col(**task.options["im2col"])
    if spec.workers != task.execution.threads:
        raise ValueError("im2col workers disagree with the execution plan")
    sch = tir.Schedule(ex.tasks[task.id].dispatched[0], seed=1, debug_mask="all")
    if spec.mode == "local":
        block = sch.get_block("flex_patch_conv")
        patch = sch.get_block("flex_patch")
        work = ex.assessment.report.workloads[task.bindings[0].workload]
        axes = task.layout.output if task.layout else work.attributes["out_layout"]
        y = work.outputs[0]
        h, w = [y.shape[y.axes.index(axis)] for axis in "HW"]

        def flatten(a, b, c, d, r):
            out = dict(zip(axes, (a, b, c, d)))
            return [(out["N"] * h + out["H"]) * w + out["W"], out["C"], r]

        # Map the block domains, not only the outer loops, so compute_at
        # can prove the contiguous M slice for every output permutation.
        sch.transform_block_layout(block, flatten)
        m, _, _ = sch.get_loops(block)
        row, _ = sch.split(m, factors=[None, spec.rows])
        sch.compute_at(patch, row, preserve_unit_loops=True)
        sch.set_scope(patch, 0, "local")
        if spec.workers > 1:
            sch.parallel(row)
    sch.enter_postproc()
    return sch


def im2col_trace(extraction, task_id):
    """Produce the schedule for the declared activation storage and M tile."""
    task = next(t for t in extraction.study.tasks if t.id == task_id)
    return patch_schedule(extraction, task).trace


def check_initializer(mod, *, fused=False):
    """Refuse an older native library that discarded the per-output correction."""
    from tvm import tir

    fn = mod["main"]
    sch = tir.Schedule(mod, seed=1)
    init = sch.get(sch.get_block("flex_patch_conv")).init
    if not (
        (len(fn.params) > 4 if fused else len(fn.params) == 4)
        and isinstance(init, tir.BufferStore)
        and isinstance(init.value, tir.BufferLoad)
        and init.value.buffer.same_as(fn.buffer_map[fn.params[2]])
    ):
        raise ValueError("missing im2col reduction initializer, rebuild TVM with the TE fix")


def im2col_space(extraction, task_id):
    """One reproducible native MS design for this storage choice and geometry."""
    from tvm import ir, meta_schedule as ms

    trace = im2col_trace(extraction, task_id)
    original = extraction.tasks[task_id].dispatched[0]

    def apply(sch):
        if not ir.structural_equal(sch.mod, original):
            raise ValueError("different im2col workload")
        trace.apply_to_schedule(sch, remove_postproc=False)
        return sch

    return ms.space_generator.ScheduleFn(apply, sch_rules=[], postprocs=[], mutator_probs={})
