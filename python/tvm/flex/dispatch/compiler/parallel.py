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

from dataclasses import dataclass, field
import hashlib
from types import MappingProxyType
from typing import Mapping, Tuple

from ...intrin.match import inventory
from ...target import plan_execution
from ...target.execution import GroupResolution
from ...target.legality import _assess


@dataclass(frozen=True)
class CPUDeployment:
    """Physical evidence independent of the requested Resources topology.

    features maps a verified ISA extension to the CPU IDs supporting it.
    objects carries the relocatable payloads needed at final link time.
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
        if type(self.vector_bytes) is not int or self.vector_bytes < 1:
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

    def link_objects(self, state):
        """Generate only the explicitly requested X60 catalog, keeping native bytes out of JSON."""
        entries = state.profile.catalog.entries if state.profile.version == 2 else ()
        panels = [e for e in entries if e.implementation.provider == "x60_panel_v1"]
        if not panels:
            return self.objects
        if self.vector_bytes != 32 or state.profile.core.name != "x60":
            raise ValueError("the panel library requires X60 with VLEN=256")
        from ...intrin.x60 import library

        return MappingProxyType({**self.objects, "x60": library(panels)})

    def assess(self, original, resources):
        """Recompute every legality decision before extraction and before materialization."""
        state = original.resolution
        if (
            state.kind != "llvm"
            or state.runtime.mode != "cpp"
            or state.runtime.threading != "thread_pool"
            or not state.runtime.affinity
            or not state.requested
            or set(state.requested) - {"rvv", "ime1"}
        ):
            raise ValueError("grouped lowering requires an RVV or IME1 target and a native pool")
        if resources.workers < state.threads:
            raise ValueError("insufficient workers for the requested thread budget")
        if not resources.pinning:
            raise ValueError("a runtime pinning adapter is required")
        if not resources.topology.get("all"):
            raise ValueError("verified physical topology required")
        cpu_ids = resources.topology["all"]
        if not set(cpu_ids).issubset(self.features.get("rvv", ())):
            raise ValueError("RVV capability is unverified for the selected CPUs")
        bits = state.options.get("flex-rvv-vlen")
        if bits is not None and (
            self.vector_bytes * 8 != bits
            or any(self.cpu_vector_bytes.get(cpu) != self.vector_bytes for cpu in cpu_ids)
        ):
            raise ValueError("exact RVV VLEN must be verified on every CPU in the pool")
        if self.vector_bytes < 16:
            raise ValueError("insufficient RVV vector length")
        for family in state.requested:
            plan = plan_execution(
                state, family=family, topology=resources.topology, pinning_supported=True
            )
            if not set(plan.cpu_ids).issubset(self.features.get(family, ())):
                raise ValueError(f"{family} capability missing for the planned CPU group")
        objects = {}
        if "ime1" in state.requested and (
            state.profile.version != 2
            or any(
                e.implementation.provider == "ime1_gemm_i8_v1"
                for e in state.profile.catalog.entries
            )
        ):
            from ...intrin.ime1 import object_digest

            if self.vector_bytes != 32:
                raise ValueError("IME1 requires exactly 32 bytes per vector register")
            objects["ime1"] = object_digest(self.objects.get("ime1"))
        external = (
            [
                e
                for e in state.profile.catalog.entries
                if e.implementation.provider == "x60_import_v1"
            ]
            if state.profile.version == 2
            else []
        )
        if external:
            if self.vector_bytes != 32 or state.profile.core.name != "x60":
                raise ValueError("the panel library requires X60 with VLEN=256")
            from ...intrin.x60 import verify_import

            objects["x60_import"] = verify_import(external, self.objects.get("x60_import"))
        if set(self.objects) != set(objects):
            raise ValueError("unexpected native object")
        payload = self.link_objects(state)
        if "x60" in payload:
            objects["x60"] = hashlib.sha256(payload["x60"]).hexdigest()
        bound = inventory(
            GroupResolution(
                **vars(state),
                features=self.features,
                vector_bytes=self.vector_bytes,
                object_digests=objects,
            )
        )
        if bound.unavailable:
            raise ValueError(f"unsupported grouped target: {dict(bound.unavailable)}")
        return _assess(bound, original.report).require_scalar()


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
    family = state.profile.catalog.get(kernel).family if kernel else None
    return plan_execution(
        state,
        family=family,
        threads=None if family else 1,
        cpu_ids=cpu_ids,
        topology=resources.topology,
        pinning_supported=resources.pinning,
    )


def _scalar_operands(ex, assessment, graph, call, args):
    """Regenerate lifted QNN correction constants for a scalar control."""
    from tvm import relay, ir, transform
    from .choices import Implementation
    from .extraction import _infer_one
    from .materialize import primitive

    work = assessment.report.workloads[call.workload_id]
    if work.op != "conv2d" or not work.quantization:
        return all(type(i) is int for i in args) and args == tuple(range(len(call.arguments)))
    op = next(
        node
        for node, ref in graph.refs.items()
        if isinstance(node, relay.Call) and getattr(ref, "source", None) == call.id
    )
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
    for call in report.occurrences:
        _, args, _, _, use = bindings[call.id]
        task = tasks[use.task]
        layer = layers[call.id]
        key = task.kernel.id if task.kernel else None
        if key and "im2col" in task.options:
            from .x60_patch import validate_operands

            validate_operands(task, report.workloads[call.workload_id], graph.arrays, call, args)
            continue
        if key != layer.selected and (not placed or use.variant == "graph.default"):
            raise ValueError(f"stale group selection for {call.id}")
        if key is None:
            if placed and (
                task.packing or not _scalar_operands(placed, assessment, graph, call, args)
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
        from .x60_patch import lower

        return lower(ex, task, original, expected.cpu_ids)
    entry = state.profile.catalog.get(key)
    if entry.digest != task.kernel.digest or task.packing != "NK-nk":
        raise ValueError("stale packed group kernel")
    if entry.implementation.provider in ("x60_panel_v1", "x60_import_v1"):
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
