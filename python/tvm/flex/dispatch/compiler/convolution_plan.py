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

"""Bind a convolution occurrence to legal, bounded position groups.

One MS workload computes every channel of one group. Its inputs are views of
the original image and the offline constant. The group index, stride and
boundary predicates belong to the image view. They are never flattened away.
"""
from dataclasses import dataclass
from math import prod

from ...intrin.panel_tensor import register_panel
from ...intrin.tensorize import register, register_compact
from ..layouts import physical_workload
from ..model import _digest
from . import crt, patch_panel
from .extraction import _tir_digest
from .native_records import implementation_signature, operand_signature
from .spatial import zero_point


@dataclass(frozen=True)
class Region:
    """A private position group and its exact ABI, including coefficient order."""

    task: object
    work: object
    entry: object
    name: str
    groups: int
    m: int
    n: int
    k: int
    access: str
    private: int
    identity: str
    spec: object
    geometry: object = None
    artifact: object = None
    gather_name: str = ""
    rescale_name: str = ""
    scatter_name: str = ""

    @property
    def product(self):
        return self.entry.native.symbol if self.entry.is_panel else self.artifact.symbol

    @property
    def local_panel(self):
        """A native full-K panel consuming a materialized private image patch."""
        return self.geometry is None and self.access == "local" and self.entry.is_panel

    @property
    def columns(self):
        return self.n // self.entry.instruction.op.n

    @property
    def update(self):
        return self.entry.instruction.op.reduction == "update"

    @property
    def pack(self):
        return self.geometry.gather if self.geometry else None

    @property
    def finish(self):
        return self.geometry.epilogue if self.geometry else None

    @property
    def pad(self):
        return zero_point(self.work)

    @property
    def symbols(self):
        result = []
        if self.pack:
            result.append(self.pack.function(self.pad))
        if self.entry.native and self.entry.native.pack_symbol:
            result.append(self.entry.native.pack_symbol)
        result.append(self.product)
        if self.finish:
            result.append(self.finish.symbol)
            if self.finish.scatter:
                result.append(self.finish.scatter)
        return tuple(result)


def _physical(ex, task, call, work, region):
    """Model the view, representation and ABI, independently of leaf identity."""
    op = region.entry.instruction.op
    g = region.geometry
    return _digest(
        "conv.physical",
        (
            call,
            ex.study.snapshot.to_dict(),
            task.abi,
            task.tir,
            task.packing,
            task.layout,
            task.execution,
            task.options.get("im2col"),
            task.options.get("fusion"),
            task.options.get("direct_qnn"),
            task.options.get("affinity_timing"),
            operand_signature(ex, task, call),
            region.entry.abi,
            region.entry.instruction.layout,
            (op.m, op.n, op.k),
            region.access,
            region.groups,
            region.k,
            work.inputs[0].shape,
            work.outputs[0].shape,
            region.pad,
            (
                region.spec.launch,
                g.lanes,
                g.width,
                g.weight_shape,
                g.alignment,
                bool(g.epilogue),
                bool(g.epilogue and g.epilogue.scatter),
            )
            if g
            else bool(region.entry.native.pack_symbol),
        ),
    )


def bind(ex, task, call):
    state = ex.assessment.resolution
    original = ex.tasks[task.id].dispatched[0]
    resources = ex.study.snapshot.resources
    if task.schedule != "fixed" or task.use_meta_schedule or _tir_digest(original) != task.tir:
        raise ValueError("expected an intact fixed deployment contract")
    work = ex.assessment.report.workloads[task.bindings[0].workload]
    if task.layout:
        work = physical_workload(work, task.layout)
    if work.op == "depthwise_conv2d":
        raise ValueError("depthwise convolution needs a channel-wise reduction")
    if work.op != "conv2d" or not task.kernel:
        raise ValueError("expected a signed convolution kernel")
    identity = implementation_signature(ex, task, call)
    if "crt" in task.options:
        spec, g, entry = crt.validate(state, resources, task, work)
        if not g.lanes:
            raise ValueError("expected a broadcast tile")
        binding = register(state, entry.id, embed_import=False)
        m = entry.instruction.op.m
        name = register_compact(binding) if g.lanes == "channels" else binding.name
        region = Region(
            task,
            work,
            entry,
            name,
            g.iterations,
            m,
            g.outputs,
            g.reduction,
            "view" if spec.method == "direct" else "local",
            g.private,
            identity,
            spec,
            g,
            binding.artifact,
        )
    else:
        if not ex.deployment or not ex.affinity_timing or "im2col" not in task.options:
            raise ValueError("expected a deployed CPU patch")
        p, spec = patch_panel.validate(state, task, work)
        if spec.mode != "local":
            raise ValueError("only bounded local patches are schedulable")
        region = cpu_region(state, task, work, p, spec, identity)
    if region.private * task.execution.threads > resources.scratch_bytes:
        raise ValueError("convolution exceeds the private memory budget")
    return _physical(ex, task, call, work, region), region


def cpu_region(state, task, work, p, spec, identity):
    """Assign the same physical layout to an update and its fixed control."""
    entry = state.profile.catalog.get(task.kernel.id)
    (m, k), _ = spec.storage(work)
    view = patch_panel.direct_view(work, k)
    private = task.private_bytes - (p.m * k if view else 0)
    if entry.is_panel:
        name, imported = register_panel(entry, k), None
    else:
        binding = register(state, entry.id, embed_import=False)
        name, imported = binding.name, binding.artifact
    return Region(
        task,
        work,
        entry,
        name,
        m // p.m,
        p.m,
        work.outputs[0].shape[-1],
        k,
        "view" if view else "local",
        private,
        identity,
        spec,
        artifact=imported,
    )


def groups(ex, call, task_ids=None):
    if not ex.independent or call not in ex.source.preserved:
        raise ValueError("expected a preserved, independently selectable occurrence")
    options = {link.task for link in ex.links if link.calls[0] == call}
    tasks = {t.id: t for t in ex.study.tasks if t.id in options}
    automatic = task_ids is None
    if automatic:
        task_ids = [
            t.id
            for t in tasks.values()
            if t.kernel
            and (
                t.options.get("crt_plan", {}).get("axis")
                or t.options.get("im2col", {}).get("mode") == "local"
            )
        ]
    if not task_ids or len(task_ids) != len(set(task_ids)) or not set(task_ids) <= tasks.keys():
        raise ValueError("expected unique eligible convolution tasks for this occurrence")
    result = {}
    for key in task_ids:
        task = tasks[key]
        if automatic and "im2col" in task.options:
            # Extraction also preserves misaligned fixed proposals for diagnostics.
            work = ex.assessment.report.workloads[task.bindings[0].workload]
            _, p = patch_panel._entry(ex.assessment.resolution, task.kernel.id)
            (m, k), _ = patch_panel.Im2Col(**task.options["im2col"]).storage(work)
            if (
                not p.fits(m, prod(work.outputs[0].shape) // m, k)
                or (m // p.m) % task.execution.threads
            ):
                continue
        physical, region = bind(ex, task, call)
        result.setdefault(physical, []).append(region)
    return result
