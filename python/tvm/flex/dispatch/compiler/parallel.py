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

"""Bind grouped fixed lowering to verified CPU capabilities and native objects."""

from dataclasses import dataclass, field, replace
import hashlib
from types import MappingProxyType
from typing import Mapping, Tuple

from ...intrin.match import inventory, target_checks
from ...target import plan_execution
from ...target.execution import GroupResolution
from ...target.legality import _assess


@dataclass(frozen=True)
class CPUDeployment:
    """Physical evidence independent of the requested Resources topology.

    features maps a verified ISA extension to the CPU IDs supporting it.
    objects carries the relocatable payloads needed at final link time.
    vector_bytes is zero when no register width is asserted.
    cpu_vector_bytes records VLENB observed separately on each usable CPU.
    An exact compilation contract requires evidence for the entire pool.
    No ABI or capability is inferred from a CPU number or thread count.
    """

    features: Mapping[str, Tuple[int, ...]]
    vector_bytes: int
    objects: Mapping[str, bytes] = field(default_factory=dict, repr=False)
    cpu_vector_bytes: Mapping[int, int] = field(default_factory=dict)

    def __post_init__(self):
        features = {}
        for feature, ids in self.features.items():
            ids = tuple(ids)
            if (
                not ids
                or len(ids) != len(set(ids))
                or any(type(i) is not int or i < 0 for i in ids)
            ):
                raise ValueError(f"invalid CPU capability list for {feature}")
            features[feature] = tuple(sorted(ids))
        if type(self.vector_bytes) is not int or self.vector_bytes < 0:
            raise ValueError("invalid vector length")
        if any(not isinstance(obj, bytes) for obj in self.objects.values()):
            raise ValueError("expected immutable native object bytes")
        widths = dict(self.cpu_vector_bytes)
        if any(
            type(cpu) is not int or cpu < 0 or type(size) is not int or size < 1
            for cpu, size in widths.items()
        ):
            raise ValueError("invalid per-CPU VLEN evidence")
        object.__setattr__(self, "cpu_vector_bytes", MappingProxyType(widths))
        object.__setattr__(self, "features", MappingProxyType(features))
        object.__setattr__(self, "objects", MappingProxyType(dict(self.objects)))

    @staticmethod
    def _entries(state):
        if state.profile.version != 2:
            return ()
        excluded = state.excluded if isinstance(state, GroupResolution) else {}
        return tuple(
            e
            for e in state.profile.catalog.entries
            if e.family in state.requested and e.id not in excluded
        )

    def verify_widths(self, state, cpus):
        """Check measured lengths for every worker a vector panel may use."""
        if any(
            e.native and (e.native.vector_bytes or e.native.min_vector_bytes)
            for e in self._entries(state)
        ):
            if any(self.cpu_vector_bytes.get(i) != self.vector_bytes for i in cpus):
                raise ValueError("missing or inconsistent VLEN evidence for the pool")

    def link_objects(self, state, *, selected=None):
        """Verify the inventory or link only the entries selected by an audited graph."""
        from ...intrin.native import link_objects

        entries = self._entries(state)
        if selected is None:
            return link_objects(entries, self.objects)
        entries = tuple(e for e in entries if e.id in selected)
        if {e.id for e in entries} != set(selected):
            raise ValueError("unverified native library selection")
        supplied = {
            e.native.library: self.objects[e.native.library] for e in entries if e.object_sha256
        }
        return link_objects(entries, supplied)

    def _incompatibility(self, state, entry, group, pool):
        """Check each alternative before asking a library to generate any code."""
        for problem in target_checks(entry, state, compute_only=True):
            return f"{problem.code}: {problem.detail}"
        native = entry.native
        if not native:
            return "missing native deployment contract"
        if native.vector_bytes and self.vector_bytes != native.vector_bytes:
            return f"requires exactly {native.vector_bytes} bytes per vector register (VLEN)"
        if self.vector_bytes < native.min_vector_bytes:
            return "insufficient vector length"
        for ext in native.pool_extensions:
            if ext not in state.profile.core.isa.extensions or not pool.issubset(
                self.features.get(ext, ())
            ):
                return f"{ext} capability missing for the pool"
        for ext in entry.requirements.extensions:
            if not group.issubset(self.features.get(ext, ())):
                return f"{ext} capability missing for the planned CPU group"
        if entry.object_sha256 and native.library not in self.objects:
            return f"missing object {native.library}"
        return None

    def assess(self, original, resources, *, tuning=False):
        """Recompute every legality decision before extraction and before materialization."""
        state = original.resolution
        if (
            state.kind != "llvm"
            or state.runtime.mode != "cpp"
            or state.runtime.threading != "thread_pool"
            or not state.runtime.affinity
            or not state.requested
        ):
            raise ValueError("grouped lowering requires requested kernels and a native pool")
        if resources.workers < state.threads:
            raise ValueError("insufficient workers for the requested thread budget")
        if not resources.pinning:
            raise ValueError("a runtime pinning adapter is required")
        if not resources.topology.get("all"):
            raise ValueError("verified physical topology required")
        cpu_ids = resources.topology["all"]
        bits = state.vector_bits
        if bits is not None and (
            self.vector_bytes * 8 != bits
            or any(self.cpu_vector_bytes.get(cpu) != self.vector_bytes for cpu in cpu_ids)
        ):
            raise ValueError("exact VLEN must be verified on every CPU in the pool")
        models = {family.name: family for family in state.profile.families}
        entries = self._entries(state)
        excluded = {}
        for family in state.requested:
            plan = plan_execution(
                state, family=family, topology=resources.topology, pinning_supported=True
            )
            group = set(plan.cpu_ids)
            for ext in models[family].requires:
                if not group.issubset(self.features.get(ext, ())):
                    raise ValueError(f"{ext} capability missing for the planned CPU group")
            choices = [e for e in entries if e.family == family]
            for entry in choices:
                reason = self._incompatibility(state, entry, group, set(cpu_ids))
                if reason:
                    excluded[entry.id] = reason
            if not any(e.id not in excluded for e in choices):
                errors = ", ".join(excluded[e.id] for e in choices) or "no native kernels"
                raise ValueError(f"unsupported grouped target {family}: {errors}")

        bound = GroupResolution(
            **vars(state),
            features=self.features,
            vector_bytes=self.vector_bytes,
            object_digests={},
            excluded=excluded,
        )
        if self.cpu_vector_bytes:
            self.verify_widths(bound, cpu_ids)
        payload = self.link_objects(bound)
        objects = {key: hashlib.sha256(data).hexdigest() for key, data in payload.items()}
        bound = inventory(replace(bound, object_digests=objects))
        if bound.unavailable:
            raise ValueError(f"unsupported grouped target: {dict(bound.unavailable)}")
        return _assess(bound, original.report, tuning=tuning).require_scalar()


def placements(requested, source, deployment):
    """Snapshot overrides by original call ID, before constants were folded."""
    if requested is None:
        return MappingProxyType({})
    if not isinstance(requested, Mapping):
        raise ValueError("call_cpu_ids must map preserved calls to CPU IDs")
    if requested and deployment is None:
        raise ValueError("call_cpu_ids requires a verified CPU deployment")
    result = {}
    for call, ids in requested.items():
        if call not in source.preserved:
            raise ValueError(f"expected a preserved source call, got {call!r}")
        if not isinstance(ids, (tuple, list)):
            raise ValueError(f"expected ordered CPU IDs for {call}")
        result[call] = tuple(ids)
    return MappingProxyType(result)


def group_plan(state, resources, kernel, cpu_ids=None):
    """Use a verified subset or the default worker budget for this call."""
    entry = state.profile.catalog.get(kernel) if kernel else None
    if entry and entry.id in state.excluded:
        raise ValueError(state.excluded[entry.id])
    family = entry.family if entry else None
    plan = plan_execution(
        state,
        family=family,
        threads=None if family else 1,
        cpu_ids=cpu_ids,
        topology=resources.topology,
        pinning_supported=resources.pinning,
    )
    if entry and any(
        not set(plan.cpu_ids) <= set(state.features.get(ext, ()))
        for ext in entry.requirements.extensions
    ):
        raise ValueError("unverified kernel capability for requested CPUs")
    return plan


def _scalar_operands(ex, assessment, graph, call, op, args):
    """Regenerate lifted QNN operands, including per-axis rescaling and offsets."""
    from tvm import relay, ir, transform
    from .choices import Implementation
    from .extraction import _infer_one
    from .materialize import primitive

    if not str(op.op.name).startswith("qnn."):
        return all(type(i) is int for i in args) and args == tuple(range(len(call.arguments)))
    with ex.target, transform.PassContext(opt_level=0, config=dict(ex.config)):
        original = primitive(
            op, call, assessment, graph, {}, Implementation(), ex.target, ex.runtime, ex.config
        )
        expected = _infer_one(original).arguments
    return len(args) == len(expected) and all(
        type(got) is int and got == want
        if type(want) is int
        else isinstance(got, relay.Constant) and ir.structural_equal(got, want)
        for got, want in zip(args, expected)
    )


def validate_weights(assessment, graph, bindings, tasks, *, placed=None):
    """Check selected kernels and regenerate all packed operands from the live constants."""
    from tvm import ir, relay
    from ...intrin.lowering import packed_weight

    constants = {}
    report = assessment.report
    layers = {layer.occurrence_id: layer for layer in assessment.layers}
    if placed:
        calls = {
            ref.source: node
            for node, ref in graph.refs.items()
            if isinstance(node, relay.Call) and hasattr(ref, "source")
        }
    absorbed = set()
    for call in report.occurrences:
        if call.id in absorbed:
            continue
        _, args, _, _, use = bindings[call.id]
        task = tasks[use.task]
        layer = layers[call.id]
        key = task.kernel.id if task.kernel else None
        if key and "im2col" in task.options:
            from .patch_panel import validate_operands

            if "fusion" in task.options:
                from .epilogue import validate_tail

                absorbed.update(
                    validate_tail(placed, assessment, graph, calls, call, use, args[3:])
                )
                args = args[:3]
            validate_operands(task, report.workloads[call.workload_id], graph.arrays, call, args)
            continue
        if key != layer.selected and (not placed or use.variant == "graph.default"):
            raise ValueError(f"stale group selection for {call.id}")
        if key is None:
            if placed and (
                task.packing
                or not _scalar_operands(placed, assessment, graph, call, calls[call.id], args)
            ):
                raise ValueError(f"stale scalar operands for {call.id}")
            continue
        match = next((c for c in layer.candidates if c.kernel_id == key), None)
        if match is None or match.reasons or match.kernel_digest != task.kernel.digest:
            raise ValueError(f"ineligible group kernel for {call.id}")
        kernel = assessment.resolution.profile.catalog.get(key)
        expected = packed_weight(
            graph.arrays,
            constants,
            call.arguments[1].source,
            match,
            kernel,
            report.workloads[call.workload_id],
        )
        if (
            len(args) != 2
            or type(args[0]) is not int
            or args[0] != 0
            or not isinstance(args[1], relay.Constant)
            or not ir.structural_equal(args[1], expected)
        ):
            raise ValueError(f"stale packed operand for {call.id}")


def fixed_program(ex, task, original, cpu_ids):
    """Distribute complete output tiles. Each reduction stays with one worker."""
    from tvm import tir, ir
    from ...intrin.tensorize import register

    state = ex.assessment.resolution
    key = task.kernel.id if task.kernel else None
    expected = group_plan(state, ex.study.snapshot.resources, key, cpu_ids)
    if (
        task.execution != expected
        or task.schedule != "fixed"
        or task.id != f"{key or 'scalar'}.fixed.{task.digest[:16]}"
    ):
        raise ValueError(f"stale group or fixed task {task.id}")
    if not task.kernel:
        if task.options.get("caller_only"):
            return original
        return ir.IRModule({"main": original["main"].with_cpu_affinity(expected.cpu_ids)})
    if "im2col" in task.options:
        from .patch_panel import lower

        return lower(ex, task, original, expected.cpu_ids)
    entry = state.profile.catalog.get(key)
    if entry.digest != task.kernel.digest or task.packing != "NK-nk":
        raise ValueError("stale packed group kernel")
    if entry.is_panel:
        from .panel import lower_panel

        program = lower_panel(original, entry, expected.cpu_ids)
        return ir.IRModule({"main": program})
    binding = register(state, key)
    tile = binding.kernel.instruction.op
    sch = tir.Schedule(original, seed=1, debug_mask="all")
    block = sch.get_block("flex_packed_dense")
    i, j, r = sch.get_loops(block)
    jo, ji = sch.split(j, factors=[None, tile.n])
    ro, ri = sch.split(r, factors=[None, tile.k])
    if tile.m > 1:
        io, ii = sch.split(i, factors=[None, tile.m])
        sch.reorder(io, jo, ro, ii, ji, ri)
    else:
        io, ii = i, ji
        sch.reorder(io, jo, ro, ji, ri)
    work = sch.fuse(io, jo)
    sch.parallel(work)
    sch.decompose_reduction(block, ro)
    sch.tensorize(ii, binding.name, preserve_unit_iters=False)
    return ir.IRModule({"main": sch.mod["main"].with_cpu_affinity(expected.cpu_ids)})


def run_grouped(module, **inputs):
    """Run one synchronous GraphModule with an exclusive, initially unbound CPU pool.

    Always restore the caller and all participating workers, including on an
    exception. Use on the same thread that owns the pool. Do not nest calls.
    Native applications must similarly invoke runtime.ResetCPUAffinity on
    both exit paths. Calling a graph executor directly leaves the group bound.
    """
    from tvm import runtime

    try:
        return module.run(**inputs)
    finally:
        runtime.reset_cpu_affinity()
