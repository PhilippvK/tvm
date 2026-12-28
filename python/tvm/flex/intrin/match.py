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

"""Deterministic matching over profile and workload data, without TVM registry side effects."""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

from .schema import Layout, Record


@dataclass(frozen=True)
class Rejection(Record):
    code: str
    detail: str


@dataclass(frozen=True)
class Candidate(Record):
    family: str
    kernel_id: Optional[str]
    kernel_digest: Optional[str]
    reasons: Tuple[Rejection, ...]
    shifts: Tuple[int, ...] = ()
    packed_bytes: int = 0


def implementation_checks(entry):
    """Distinguish expressible descriptors from the exact contracts of compiled providers."""
    op = entry.instruction.op
    provider = entry.implementation.provider
    if entry.leaf is not None:
        from .library import validate

        try:
            validate(entry)
        except ValueError as err:
            yield Rejection("implementation", str(err))
        return
    if entry.options.loop is not None:
        yield Rejection("options", "explicit reduction loops require a declared leaf")
    if entry.options.pie is not None and provider not in ("pie_dot_i8_loop_v1", "pie_qacc_i8_v1"):
        yield Rejection("options", "PIE loop options require the corresponding generator")
    if provider in ("x60_panel_v1", "x60_import_v1"):
        from .x60 import panel_for

        try:
            panel_for(entry)
        except ValueError as err:
            yield Rejection("implementation", str(err))
        return
    if entry.options.row_group is not None:
        yield Rejection("options", "row grouping requires a full-reduction kernel")
    if provider == "pie_qacc_i8_v1":
        from .pie import qacc

        try:
            template = qacc(
                op.k,
                "channels" if op.m == 1 else "positions",
                reduction=op.reduction,
                loop=entry.options.pie,
            )
        except ValueError as err:
            yield Rejection("shape", str(err))
            return
        if (
            entry.family != template.family
            or entry.instruction != template.instruction
            or entry.abi != template.abi
            or entry.implementation != template.implementation
            or entry.requirements != template.requirements
            or entry.options != replace(template.options, inline=entry.options.inline)
        ):
            yield Rejection("implementation", "invalid QACC tile, layout, ABI or generator options")
        return
    ime = provider == "ime1_gemm_i8_v1"
    expected_layout = Layout(strides="strided") if ime else Layout()
    if entry.instruction.layout != expected_layout:
        yield Rejection("layout", "provider requires its declared MK, NK and MN order and strides")
    if op.reduction != "update":
        yield Rejection("reduction", "the reference schedules initialize separately")
    templates = {
        "dot_i8_v1": ("dot", 1, op.k == 4, "int8", "value", None),
        "dot_i8_loop_v1": ("dot", 1, op.k <= 64, "int8", "value", None),
        "pie_dot_i8_v1": ("dot", 1, op.k == 16, "int8", "value", None),
        "pie_dot_i8_loop_v1": ("dot", 1, True, "int8", "value", None),
        "multi_i8_v1": ("multi_dot", op.n, 2 <= op.n <= 16 and op.k <= 64, "int8", "pointer", None),
        "dot_f32_v1": ("dot", 1, op.k <= 64, "float32", "value", None),
        "ime1_gemm_i8_v1": ("gemm", 4, op.k == 8, "int8", "pointer", None),
        "rvv_multi_i8_v1": ("multi_dot", 4, op.k == 4, "int8", "pointer", None),
        "arm_smlad_v1": ("dot", 1, op.k == 2, "int8", "value", "int16"),
    }
    kind, n, k_ok, dtype, passing, lane = templates[provider]
    if (
        op.m != (4 if ime else 1)
        or (len(entry.abi.order) == 5) != ime
        or "k" in entry.abi.order
        or op.n != n
        or op.kind != kind
        or not k_ok
        or op.lhs != dtype
        or op.rhs != dtype
        or entry.abi.passing != passing
        or entry.instruction.lane_dtype != lane
    ):
        yield Rejection("implementation", f"unsupported tile or ABI for {provider}")
    options = entry.options
    if provider == "pie_dot_i8_loop_v1":
        from .pie import check_loop

        try:
            check_loop(entry)
        except ValueError as err:
            yield Rejection("implementation", str(err))
    if provider in ("pie_dot_i8_v1", "pie_dot_i8_loop_v1"):
        if entry.family != "pie" or "pie" not in entry.requirements.extensions:
            yield Rejection("extension", "PIE dot requires the pie family and extension")
        if any((options.unroll, options.vectorize, options.interleave, options.explicit_unroll)):
            yield Rejection("options", "PIE uses explicit instruction bundles")
    if ime and (
        entry.family != "ime1" or not {"ime1", "rvv"}.issubset(entry.requirements.extensions)
    ):
        yield Rejection(
            "extension", "IME1 requires the ime1 family and both ime1 and rvv extensions"
        )
    if provider in ("dot_i8_v1", "arm_smlad_v1", "rvv_multi_i8_v1", "ime1_gemm_i8_v1") and any(
        (options.unroll, options.vectorize, options.interleave)
    ):
        yield Rejection("options", "fixed unrolled code has no loop for hints")
    if provider == "rvv_multi_i8_v1" and "rvv" not in entry.requirements.extensions:
        yield Rejection("extension", "vector widening update requires the rvv extension")
    if provider == "arm_smlad_v1" and "packed_dotp" not in entry.requirements.extensions:
        yield Rejection("extension", "SMLAD requires an explicit packed_dotp extension")


def target_checks(entry, resolution, *, compute_only=False):
    """Filter before considering a layer. Unknown resource availability is insufficient."""
    from ..target.execution import GroupResolution

    yield from implementation_checks(entry)
    req = entry.requirements
    core = resolution.profile.core
    isa = core.isa
    if resolution.kind not in req.kinds:
        yield Rejection("backend", str(resolution.kind))
    if resolution.runtime.mode not in req.runtimes:
        yield Rejection("runtime", resolution.runtime.mode)
    for name in req.extensions:
        if name not in isa.extensions:
            yield Rejection("extension", name)
    if entry.leaf is not None:
        from .library import machine_matches

        if not machine_matches(entry.leaf.machine, resolution):
            yield Rejection("target", "deployment violates the leaf machine contract")
    # Do not let a weaker external descriptor bypass the device contract.
    if entry.implementation.provider in (
        "pie_dot_i8_v1",
        "pie_dot_i8_loop_v1",
        "pie_qacc_i8_v1",
    ) and (
        core.name != "esp32_p4"
        or resolution.kind != "c"
        or resolution.runtime.mode != "crt"
        or not (
            resolution.threads == 1
            or (
                resolution.threads == core.count == 2
                and resolution.runtime.threading == "external"
                and resolution.runtime.affinity
                and core.cpu_ids == (0, 1)
            )
        )
        or isa.arch != "riscv"
        or isa.xlen != 32
        or isa.endian != "little"
        or resolution.options.get("mtriple") != "riscv32-unknown-elf"
    ):
        yield Rejection(
            "target", "PIE requires ESP32-P4 RV32 C/CRT with one worker or a pinned pair"
        )
    if entry.implementation.provider == "arm_smlad_v1" and (
        resolution.options.get("mcpu") not in ("cortex-m4", "cortex-m7")
        or not str(resolution.options.get("mtriple", "")).startswith("thumbv7em-")
    ):
        yield Rejection(
            "target", "SMLAD requires a verified Cortex-M4 or Cortex-M7 toolchain profile"
        )
    panel = entry.implementation.provider in ("x60_panel_v1", "x60_import_v1")
    panel_key = "x60_import" if entry.object_sha256 else "x60"
    if panel:
        if core.name != "x60" or not compute_only and not isinstance(resolution, GroupResolution):
            yield Rejection(
                "affinity", "full-reduction X60 panels require the verified grouped compiler"
            )
        elif isinstance(resolution, GroupResolution) and (
            resolution.vector_bytes != 32
            or panel_key not in resolution.object_digests
            or (
                entry.object_sha256 is not None
                and resolution.object_digests.get(panel_key) != entry.object_sha256
            )
        ):
            yield Rejection("target", "X60 requires the verified object and VLEN=256")
    rvv = entry.implementation.provider == "rvv_multi_i8_v1" or (panel and entry.family == "rvv")
    ime = entry.implementation.provider == "ime1_gemm_i8_v1" or (panel and entry.family == "ime1")
    if (rvv or ime) and (
        resolution.kind != "llvm"
        or resolution.runtime.mode != "cpp"
        or isa.arch != "riscv"
        or isa.xlen != 64
        or isa.endian != "little"
        or not str(resolution.options.get("mtriple", "")).startswith("riscv64-")
        or resolution.options.get("mabi") != "lp64d"
        or not {"+v", "+f", "+d"}.issubset(resolution.options.get("mattr", ()))
    ):
        yield Rejection(
            "target", "RVV requires RV64 little-endian LLVM, C++ runtime, lp64d and +f,+d,+v"
        )
    if entry.family not in resolution.requested:
        yield Rejection("request", entry.family)
    family = next((f for f in resolution.profile.families if f.name == entry.family), None)
    if family is None:
        yield Rejection("family", "family absent from profile")
    elif isinstance(resolution, GroupResolution):
        if not (
            (
                ime
                and family.group != "all"
                and (panel_key if panel else "ime1") in resolution.object_digests
            )
            or (rvv and family.name == "rvv" and family.group == "all")
        ):
            yield Rejection("affinity", "kernel does not support this CPU group")
    # A plain Target can describe the compute during extraction. Only the
    # bound schedule may import a kernel with a placement requirement.
    elif not compute_only and (
        ime or family.group != "all" or (core.groups and not (rvv and resolution.threads == 1))
    ):
        yield Rejection("affinity", "no verified pinning adapter is attached to this lowering")
    needed = {entry.abi.lhs, entry.abi.rhs, entry.abi.accumulator}
    if entry.instruction.lane_dtype:
        needed.add(entry.instruction.lane_dtype)
    if not needed.issubset(isa.scalar_dtypes):
        yield Rejection("dtype", f"unavailable storage or lane types {sorted(needed)}")
    if req.scope != "global":
        yield Rejection("memory", "reference tile buffers use global memory")
    if req.workspace:
        yield Rejection("workspace", "no external scratch allocation in the reference schedule")
    natural = 4 if entry.abi.lhs == "float32" else 1
    if req.alignment > natural:
        yield Rejection("alignment", f"only natural {natural}-byte alignment is guaranteed")


def entries_for(resolution, family):
    """Use only the frozen catalog. Legacy targets have no implementation snapshot."""
    profile = resolution.profile
    if profile.version == 1:
        return ()
    found = profile.catalog.find(family=family)
    return tuple(sorted(found, key=lambda k: (-k.priority, k.id)))


def residual_checks(entry, resolution):
    """Only contiguous byte loads are guaranteed by the fixed CRT join."""
    req = entry.requirements
    core = resolution.profile.core
    family = next((f for f in resolution.profile.families if f.name == entry.family), None)
    if not family or entry.family not in resolution.requested:
        yield Rejection("request", entry.family)
    elif family.group != "all" or core.groups:
        yield Rejection("affinity", "a restricted execution group requires a placement adapter")
    elif not set(family.requires).issubset(core.isa.extensions):
        yield Rejection("extension", entry.family)
    if resolution.kind != "c" or resolution.kind not in req.kinds:
        yield Rejection("backend", resolution.kind)
    if resolution.runtime.mode != "crt" or resolution.runtime.mode not in req.runtimes:
        yield Rejection("runtime", resolution.runtime.mode)
    if not set(req.extensions).issubset(core.isa.extensions):
        yield Rejection("extension", entry.id)
    if not {"int8", "int32"}.issubset(core.isa.scalar_dtypes):
        yield Rejection("dtype", entry.id)
    if req.scope != "global" or req.workspace or req.alignment > 1:
        yield Rejection("storage", entry.id)


def inventory(resolution):
    """Report statically available families without inferring workload compatibility."""
    enabled = []
    unavailable = {}
    for family in resolution.requested:
        entries = entries_for(resolution, family)
        errors = [tuple(target_checks(e, resolution)) for e in entries]
        if resolution.profile.version == 2:
            errors.extend(
                tuple(residual_checks(e, resolution))
                for e in resolution.profile.catalog.residuals or ()
                if e.family == family
            )
        if any(not reasons for reasons in errors):
            enabled.append(family)
        elif not errors:
            unavailable[family] = "no registered kernel implementation"
        else:
            unavailable[family] = ", ".join(dict.fromkeys(r.code for rs in errors for r in rs))
    return replace(resolution, enabled=tuple(enabled), unavailable=unavailable)


def _geometry(work):
    if work.op == "dense":
        if len(work.inputs[0].shape) != 2:
            return Rejection("shape", "reference dense expects rank two")
    elif work.op == "conv2d":
        attrs = work.attributes
        if not (
            attrs.get("variant") == "pointwise"
            and attrs["data_layout"] == attrs["out_layout"] == "NHWC"
            and attrs["kernel_layout"] == "HWIO"
            and attrs["strides"] == attrs["dilation"] == (1, 1)
            and not any(attrs["padding"])
        ):
            return Rejection(
                "layout", "pointwise needs NHWC/HWIO, unit stride and dilation, no padding"
            )
    else:
        return Rejection("operation", work.op)
    return None


def _match(entry, resolution, work, occurrence, layer):
    from ..target.legality import exact_recode

    reasons = list(target_checks(entry, resolution))
    reason = _geometry(work)
    if reason is not None:
        reasons.append(reason)
    elif layer.constant_only:
        reasons.append(Rejection("constant", "leave constant expressions to the host evaluator"))
    for text in layer.scalar_errors:
        reasons.append(Rejection("scalar", text))
    for text in layer.rewrite_blockers:
        reasons.append(Rejection("accumulator" if "accumulator" in text else "workload", text))
    op = entry.instruction.op
    product = work.gemm
    packed = 0
    shifts = [0, 0]
    if product:
        if (
            product.groups != 1
            or not product.m
            or not product.n
            or not product.k
            or product.m % op.m
            or product.n % op.n
            or product.k % op.k
        ):
            reasons.append(Rejection("shape", f"requires full {op.m}x{op.n}x{op.k} tiles"))
        elif (
            entry.implementation.provider == "pie_qacc_i8_v1"
            and op.reduction == "initialize"
            and product.k != op.k
        ):
            reasons.append(Rejection("shape", "fresh QACC must cover the entire reduction"))
        if entry.implementation.provider in ("x60_panel_v1", "x60_import_v1") and not reasons:
            group = entry.options.row_group
            if product.m % (op.m * group) or product.k % (op.k * entry.options.unroll):
                reasons.append(
                    Rejection("shape", "requires complete row groups and unrolled reductions")
                )
        if work.outputs[0].dtype != op.accumulator:
            reasons.append(Rejection("dtype", f"requires {op.accumulator} accumulation"))
        for index, dest in enumerate((op.lhs, op.rhs)):
            if not work.quantization:
                if work.inputs[index].dtype != dest:
                    reasons.append(Rejection("dtype", f"input {index} requires {dest}"))
                continue
            q = work.quantization[index]
            try:
                proof = exact_recode(q, dest)
            except ValueError as err:
                reasons.append(Rejection("dtype", str(err)))
                continue
            if any(proof.destination.zero_point):
                reasons.append(
                    Rejection("zero_point", f"input {index} requires nonzero compensation")
                )
            shifts[index] = proof.delta
        if any(shifts) and "int16" not in resolution.profile.core.isa.scalar_dtypes:
            reasons.append(Rejection("dtype", "signedness conversion requires a widened temporary"))
        if op.n > 1 or work.op == "conv2d" or shifts[1]:
            if occurrence.weight is None:
                reasons.append(
                    Rejection("packing", "offline weight transformation needs a constant")
                )
            elif product.n and product.k:
                # A QDQ weight can describe integer storage for a floating
                # contraction. Count the bytes of the actual consumer layout.
                from numpy import dtype

                packed = product.n * product.k * dtype(op.rhs).itemsize
                original = occurrence.weight.analysis.raw_bytes
                if packed > original:
                    reasons.append(
                        Rejection("storage", f"packing would expand {original} to {packed} bytes")
                    )
    elif reason is None:
        reasons.append(Rejection("shape", "missing contraction geometry"))
    return Candidate(entry.family, entry.id, entry.digest, tuple(reasons), tuple(shifts), packed)


def select(resolution, work, occurrence, layer):
    """Choose one unambiguous entry by requested family order and descending priority."""
    candidates = []
    valid = {}
    for family in resolution.requested:
        entries = entries_for(resolution, family)
        # A family with only residual tiles is matched after joint QNN fusion.
        if not entries and family in resolution.unavailable:
            candidates.append(
                Candidate(
                    family, None, None, (Rejection("unavailable", resolution.unavailable[family]),)
                )
            )
        for entry in entries:
            match = _match(entry, resolution, work, occurrence, layer)
            candidates.append(match)
            if not match.reasons:
                valid.setdefault(family, []).append(entry)
    selected = None
    if valid:
        first = next(iter(valid.values()))
        best = [entry.id for entry in first if entry.priority == first[0].priority]
        if len(best) == 1:
            selected = best[0]
        else:
            tie = Rejection("ambiguous", "equal priority matches " + ", ".join(best))
            candidates = [
                replace(c, reasons=(tie,)) if c.kernel_id in best else c for c in candidates
            ]
    return replace(
        layer, candidates=tuple(candidates), selected=selected, eligible_families=tuple(valid)
    )
