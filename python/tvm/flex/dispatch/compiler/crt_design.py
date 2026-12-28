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

"""Derive CRT candidates from a signed workload, target and typed leaf contracts.

A proposal describes one complete compute, including its materializations.
Outer-loop factors are an experiment policy, independent of leaf identities.
"""
from dataclasses import dataclass, replace
from math import frexp, isfinite
from statistics import median
from typing import Optional, Tuple

from ..._schema import _Node
from ...intrin.library import orientation, specialize
from ...intrin.match import target_checks
from ...target.binding import _encode, resolve
from ...target.catalog import CatalogProfile
from ..model import Resources
from .choices import Implementation
from .crt import CRTContraction, _geometry, contract, _stage
from .fusion import policy as fusion_policy
from .residual import crt_residual_menu


@dataclass(frozen=True)
class CRTPolicy(_Node):
    """Limits on the tested space, separate from architectural legality."""

    launches: Tuple[int, ...] = (0,)
    paths: str = "preferred"
    direct_qnn: bool = True
    fused: bool = True
    transforms: bool = True
    pack_controls: bool = False
    residuals: bool = True
    scalar_alignment: int = 1
    allow_hardware: bool = False
    minimum_trips: int = 1
    scalar_factors: Tuple[int, ...] = (1,)
    dot_factors: Tuple[int, ...] = (1,)
    channel_factors: Tuple[int, ...] = (1,)
    position_factors: Tuple[int, ...] = (1,)

    def _check(self):
        if (
            not self.launches
            or min(self.launches) < 0
            or len(set(self.launches)) != len(self.launches)
        ):
            raise ValueError("use distinct nonnegative launch widths")
        if self.paths not in ("all", "preferred") or self.minimum_trips < 1:
            raise ValueError("invalid path or trip policy")
        if not 1 <= self.scalar_alignment <= 4096 or self.scalar_alignment & (
            self.scalar_alignment - 1
        ):
            raise ValueError("invalid control alignment")
        for factors in (
            self.scalar_factors,
            self.dot_factors,
            self.channel_factors,
            self.position_factors,
        ):
            if not factors or min(factors) < 1 or len(set(factors)) != len(factors):
                raise ValueError("invalid output factors")


def _target(profile, requested, workers):
    from tvm.target import Target

    return Target(
        dict(
            kind="c",
            device="flex_cpu",
            profile=profile.name,
            intrinsics=list(requested),
            **{"flex-profile-data": _encode(profile), "num-cores": workers},
        )
    )


@dataclass(frozen=True)
class CRTProposal(_Node):
    """One implementation (or rejection), with admitted OC schedule factors."""

    call: str
    kind: str
    launch: int
    mode: str
    k: int
    private: int
    impl: Optional[Implementation]
    factors: Tuple[int, ...]
    reason: Optional[str]
    method: Optional[str] = None
    origin: Optional[str] = None

    @property
    def kernel(self):
        return self.impl.crt.kernel if self.impl and self.impl.crt else None


@dataclass(frozen=True)
class CRTDesign:
    """The same immutable catalog may serve cuts and the full source graph."""

    profile: CatalogProfile
    resources: Resources
    points: Tuple[CRTProposal, ...]
    requested: Tuple[str, ...]

    @property
    def target(self):
        return _target(self.profile, self.requested, self.resources.workers)

    @property
    def per_call(self):
        result = {}
        for point in self.points:
            if point.reason is None:
                result.setdefault(point.call, []).append(point)
        return {key: tuple(value) for key, value in result.items()}

    def select(self, call, observations, *, workers, hardware=False):
        """Rank a complete pool of (proposal, factor, seconds) records for one call.

        A fixed residual has factor 1. Observations from a superset of the
        requested pool are allowed. Tie-break by width, software before HW,
        then declaration order. Use the same records for every capacity.
        """
        if (
            type(workers) is not int
            or not 1 <= workers <= self.resources.workers
            or type(hardware) is not bool
        ):
            raise ValueError("invalid measurement pool")
        keys = [(p, f) for p in self.per_call.get(call, ()) for f in p.factors]
        valid = [(p, f) for p, f in keys if p.launch <= workers and (hardware or p.mode != "hw")]
        times = {}
        for point, factor, seconds in observations:
            key = point, factor
            if type(factor) is not int or key not in keys or key in times:
                raise ValueError("duplicate or foreign CRT observation")
            samples = tuple(seconds)
            if not samples or not all(isfinite(x) and x > 0 for x in samples):
                raise ValueError("expected positive measurements")
            times[key] = median(samples)
        if not valid or any(key not in times for key in valid):
            raise ValueError("incomplete CRT calibration")
        return min(valid, key=lambda pair: (times[pair], pair[0].launch, pair[0].mode == "hw"))


def _rescale_possible(report, sequence):
    """Screen the shift interval. HighWord proves the entire lowered store separately."""
    if not report.tflite_double_rounding:
        return False
    acc, out = report.workloads[sequence[-1].workload_id].quantization
    for scale in acc.scale:
        mantissa, exponent = frexp(scale / out.scale[0])
        if int(mantissa * (1 << 31) + 0.5) == 1 << 31:
            exponent += 1
        if not -21 <= exponent <= -1:
            return False
    return True


def _extras(state, entry, g, *, rescale):
    """Match optional fast paths by semantics, layout and shape."""
    pack = finish = None
    for t in sorted(
        state.profile.catalog.transforms or (), key=lambda t: (-t.priority, t.identity, t.id)
    ):
        try:
            _stage(state, t.id, t.operation, entry)
        except ValueError:
            continue
        if t.operation == "gather_transpose_i8":
            if pack is None and t.accepts_panel(g.width, g.channels):
                pack = t.id
        elif (
            rescale
            and finish is None
            and g.width == t.rows
            and not (g.rows % t.rows or g.outputs % t.columns)
        ):
            finish = t.id
    return pack, finish


def _excluded(template, mode, k, limits):
    leaf = template.leaf
    if mode == "hw" and not limits.allow_hardware:
        return "disabled"
    if leaf:
        if k < leaf.minimum:
            return "short"
        if k > leaf.maximum:
            return "limit"
        if mode == "hw":
            trips = (k - leaf.prefix) // leaf.step
            if trips < limits.minimum_trips:
                return "short"
            if trips > template.options.loop.limit:
                return "limit"
    return None


def _points(report, index, state, resources, limits, entries, denied):
    call = report.occurrences[index]
    work = report.workloads[call.workload_id]
    direct_qnn = bool(work.quantization) and limits.direct_qnn
    fused = limits.fused and direct_qnn
    sequence = report.occurrences[index : index + 3]
    try:
        if fused:
            fusion_policy(report, sequence, None)
        local = _geometry(work, CRTContraction("local"), direct=direct_qnn)
    except ValueError as err:
        yield CRTProposal(call.id, "contraction", 0, "fixed", 0, 0, None, (), str(err))
        return
    contiguous = local.dense or (local.kh * local.kw == 1 and not any(work.attributes["padding"]))
    rescale = fused and limits.transforms and _rescale_possible(report, sequence)
    catalog = state.profile.catalog
    enabled = [t for t in catalog.entries if t.family in state.requested]
    span_dots = [
        t
        for t in enabled
        if t.id not in denied
        and t.leaf
        and t.leaf.extent == "physical"
        and (t.options.loop is None or t.options.loop.mode == "sw")
    ]

    for template in [None] + enabled:
        kind = "scalar"
        mode = "fixed"
        granule = limits.scalar_alignment
        if template:
            try:
                kind = orientation(template) or "dot"
            except ValueError as err:
                yield CRTProposal(call.id, "unsupported", 0, mode, 0, 0, None, (), str(err))
                continue
            mode = template.options.loop.mode if template.options.loop else "sw"
            if kind == "dot":
                granule = template.leaf.granule if template.leaf else template.instruction.op.k
        use_direct = (
            contiguous
            and not local.depthwise
            and kind != "positions"
            and not local.channels % granule
        )
        methods = (
            ("direct", "local") if limits.paths == "all" else ("direct" if use_direct else "local",)
        )
        for method in methods:
            physical = (
                local.channels
                if method == "direct"
                else (local.reduction + granule - 1) // granule * granule
            )
            k = physical if kind in ("scalar", "dot") else local.reduction
            if (
                template
                and kind == "dot"
                and limits.paths == "preferred"
                and span_dots
                and (not template.leaf or template.leaf.extent == "fixed")
                and any(
                    t.family == template.family
                    and t.leaf.granule == granule
                    and t.leaf.minimum <= physical <= t.leaf.maximum
                    for t in span_dots
                )
            ):
                # Under this budget prefer a complete reduction over a repeated dot.
                continue
            issue = None
            if call.weight is None:
                issue = "dynamic"
            elif template and method == "direct" and local.depthwise:
                issue = "depthwise"
            elif template and method == "direct" and kind == "dot" and local.channels % granule:
                issue = "channel"
            elif template:
                issue = denied.get(template.id) or _excluded(template, mode, k, limits)
            point_state = state
            entry = None
            geometry = None
            spec = None
            if not issue:
                try:
                    if template:
                        entry = specialize(template, k)
                        profile = replace(state.profile, catalog=replace(catalog, entries=(entry,)))
                        point_state = replace(state, profile=profile)
                    matched = method == "direct" and not entry and limits.pack_controls
                    spec = CRTContraction(
                        method,
                        kernel=entry.id if entry else None,
                        pack_weights=True if matched else None,
                        alignment=None if entry else limits.scalar_alignment,
                    )
                    geometry, _ = contract(point_state, work, spec)
                    if limits.transforms and geometry.lanes == "positions":
                        pack, finish = _extras(point_state, entry, geometry, rescale=rescale)
                        spec = replace(spec, pack_input=pack, requantize=finish)
                        geometry, _ = contract(point_state, work, spec)
                except ValueError as err:
                    issue = str(err)
            for launch in limits.launches:
                reason = issue
                if launch > resources.workers:
                    reason = "capacity"
                if not reason and launch > geometry.iterations:
                    reason = "work"
                private = geometry.private if geometry else 0
                if not reason and max(launch, 1) * private > resources.scratch_bytes:
                    reason = "scratch"
                factors = ()
                impl = None
                if not reason:
                    extent = geometry.outputs // (geometry.width if kind == "channels" else 1)
                    allowed = {
                        "positions": limits.position_factors,
                        "channels": limits.channel_factors,
                        "dot": limits.dot_factors,
                        "scalar": limits.scalar_factors,
                    }[kind]
                    factors = tuple(f for f in allowed if extent % f == 0)
                    if not factors:
                        reason = "factor"
                    else:
                        if entry and entries.setdefault(entry.id, entry) != entry:
                            raise ValueError("two different specializations produced the same ID")
                        impl = Implementation(
                            crt=replace(spec, launch=launch),
                            qnn="direct" if direct_qnn else None,
                            fuse="bias_requantize" if fused else None,
                        )
                yield CRTProposal(
                    call.id,
                    kind,
                    launch,
                    mode,
                    k,
                    private,
                    impl,
                    factors,
                    reason,
                    method,
                    template.id if template else None,
                )


def crt_design(report, target, *, scratch_bytes, policy=CRTPolicy()):
    """Specialize approved catalog families for a graph and return a replayable target.

    Accept a standard flex_cpu target with a profile and -intrinsics, or an
    in-memory catalog profile (all its families, all its declared workers).
    Hardware loops require an explicit policy opt-in as well as an eligible
    artifact. A deployment must also validate the linked code and runtime.
    """
    if isinstance(target, CatalogProfile):
        target = _target(target, tuple(f.name for f in target.families), target.core.count or 1)
    state = resolve(target, runtime="crt")
    if state.kind != "c" or not isinstance(state.profile, CatalogProfile):
        raise ValueError("expected a C/CRT catalog profile")
    workers = state.threads
    topology = {}
    if workers > 1:
        ids = state.profile.core.cpu_ids or ()
        if not (
            len(ids) == workers and state.runtime.threading == "external" and state.runtime.affinity
        ):
            raise ValueError("parallel CRT requires an external pinned worker set")
        topology = {"all": ids}
    resources = Resources("crt", workers, scratch_bytes, topology, bool(topology))
    entries, points = {}, []
    denied = {}
    for template in state.profile.catalog.entries:
        error = next(target_checks(template, state), None)
        if error is not None:
            denied[template.id] = str(error)
    residual = {}
    if policy.residuals:
        launches = tuple(i for i in policy.launches if i <= workers and i in (0, 2))
        if launches:
            residual = crt_residual_menu(report, launches=launches)
    for index, call in enumerate(report.occurrences):
        if report.workloads[call.workload_id].op in ("dense", "conv2d", "depthwise_conv2d"):
            points.extend(_points(report, index, state, resources, policy, entries, denied))
        for impl in residual.get(call.id, ()):
            points.append(
                CRTProposal(
                    call.id, "residual", impl.residual.launch, "fixed", 0, 0, impl, (1,), None
                )
            )
    catalog = replace(state.profile.catalog, entries=tuple(entries.values()))
    profile = replace(state.profile, catalog=catalog)
    return CRTDesign(profile, resources, tuple(points), state.requested)
