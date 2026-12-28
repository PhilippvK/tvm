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

"""Bounded model-driven choices for fused signed QNN on the P4 CRT target."""
from dataclasses import dataclass
from math import frexp, isfinite
from statistics import median
from typing import Optional, Tuple

from ..._schema import _Node
from ...target.catalog import CatalogProfile
from ..model import Resources
from .choices import Implementation
from .crt import CRTContraction, _geometry, qacc_geometry
from .fusion import policy
from .residual import crt_residual_menu


@dataclass(frozen=True)
class PIEProposal(_Node):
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


@dataclass(frozen=True)
class PIEDesign:
    """The same immutable catalog may serve cuts and the full source graph."""

    profile: CatalogProfile
    resources: Resources
    points: Tuple[PIEProposal, ...]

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
                raise ValueError("duplicate or foreign PIE observation")
            samples = tuple(seconds)
            if not samples or not all(isfinite(x) and x > 0 for x in samples):
                raise ValueError("expected positive measurements")
            times[key] = median(samples)
        if not valid or any(key not in times for key in valid):
            raise ValueError("incomplete PIE calibration")
        return min(valid, key=lambda pair: (times[pair], pair[0].launch, pair[0].mode == "hw"))


def _lanes(report, sequence, g):
    """Screen the shift range. Actual TIR and constant bounds are proved in HighWord."""
    if g.rows % 16 or not report.tflite_double_rounding:
        return None
    acc, out = report.workloads[sequence[-1].workload_id].quantization
    for scale in acc.scale:
        mantissa, exponent = frexp(scale / out.scale[0])
        if int(mantissa * (1 << 31) + 0.5) == 1 << 31:
            exponent += 1
        if not -21 <= exponent <= -1:
            return None
    return "pie_vector" if g.outputs % 8 == 0 else "hoisted"


def _hw_reason(count, limit):
    if limit is None:
        return "disabled"
    if count < 4:
        return "short"
    return "limit" if count > limit else None


def _contractions(report, sequence, resources, hardware_limit, entries):
    from ...intrin import pie
    from ...intrin.schema import PIELoop

    first = sequence[0]
    work = report.workloads[first.workload_id]
    try:
        policy(report, sequence, None)
        local = _geometry(work, CRTContraction("local"), direct=True)
    except ValueError as err:
        yield PIEProposal(first.id, "contraction", 0, "fixed", 0, 0, None, (), str(err))
        return
    contiguous = local.dense or (local.kh * local.kw == 1 and not any(work.attributes["padding"]))
    direct = contiguous and not local.depthwise and local.channels % 16 == 0
    rescale = _lanes(report, sequence, local)
    for kind in ("scalar", "xacc", "channels", "positions"):
        method = "direct" if direct and kind != "positions" else "local"
        g = _geometry(work, CRTContraction(method), direct=True)
        k = g.stride
        private = g.private
        issue = None
        extent = g.outputs
        pack = epilogue = None
        steps = (1,)
        if kind in ("channels", "positions"):
            k = g.reduction
            g, issue = qacc_geometry(work, g, method, kind)
            if not issue:
                private = g.private
                if kind == "positions":
                    if g.channels % 16 == 0:
                        pack = "pie_zip"
                    epilogue = rescale
                    if epilogue == "pie_vector":
                        private += 8 * 16 + 15
                    steps = (1, 2, 8)
                else:
                    extent //= 16
                    steps = (1, 2)
        factors = tuple(f for f in steps if extent % f == 0)
        modes = ("fixed",) if kind == "scalar" else ("sw", "hw")
        for mode in modes:
            reason = issue
            kernel = None
            if mode == "hw":
                trips = k // 32 if kind == "xacc" else (k - 2) // 8
                reason = reason or _hw_reason(trips, hardware_limit)
            if not reason and kind == "xacc":
                shape = ("fixed", 16) if k == 16 else (mode, 32)
                choice = next(
                    x
                    for x in pie.choices(k, hardware_limit=hardware_limit)
                    if (x.mode, x.body) == shape
                )
                kernel, reason = choice.entry, choice.reason
            if not reason and kind in ("channels", "positions"):
                loop = PIELoop(mode, 128, hardware_limit) if mode == "hw" else None
                kernel = pie.qacc(k, kind, reduction="initialize", loop=loop)
            for launch in (0, 2):
                reject = reason
                if not reject and launch > resources.workers:
                    reject = "capacity"
                if not reject and launch > g.iterations:
                    reject = "work"
                if not reject and max(1, launch) * private > resources.scratch_bytes:
                    reject = "scratch"
                impl = None
                if not reject:
                    if kernel:
                        entries[kernel.id] = kernel
                    spec = CRTContraction(
                        method,
                        launch,
                        kernel.id if kernel else None,
                        pack_weights=True if direct and kind == "scalar" else None,
                        pack_input=pack,
                        requantize=epilogue,
                    )
                    impl = Implementation(crt=spec, qnn="direct", fuse="bias_requantize")
                yield PIEProposal(
                    first.id,
                    kind,
                    launch,
                    mode,
                    k,
                    private,
                    impl,
                    () if reject else factors,
                    reject,
                )


def pie_design(report, *, workers=1, scratch_bytes=0, hardware_limit=None):
    """Propose one policy for signed fused contractions and closed residual joins.

    Bound the inner family to a two-vector XACC body or eight QACC steps,
    including an exact tail. A hardware body needs at least four trips.
    The host must additionally validate instruction placement and RTOS state
    ownership. Each contraction still goes through extraction, proof of
    requantization, and crt_space before an observation can be accepted.
    """
    from ...intrin import pie

    if type(workers) is not int or workers not in (1, 2):
        raise ValueError("PIE supports one or two workers")
    if hardware_limit is not None and (
        type(hardware_limit) is not int or not 1 <= hardware_limit <= 4095
    ):
        raise ValueError("invalid hardware loop iteration limit")
    resources = Resources(
        "crt", workers, scratch_bytes, {"all": (0, 1)} if workers == 2 else {}, workers == 2
    )
    entries, points = {}, []
    residual = crt_residual_menu(report, launches=(0, 2) if workers == 2 else (0,))
    for index, call in enumerate(report.occurrences):
        if call.operator in ("qnn.conv2d", "qnn.dense"):
            sequence = report.occurrences[index : index + 3]
            points.extend(_contractions(report, sequence, resources, hardware_limit, entries))
        for impl in residual.get(call.id, ()):
            points.append(
                PIEProposal(
                    call.id, "residual", impl.residual.launch, "fixed", 0, 0, impl, (1,), None
                )
            )
    return PIEDesign(pie.profile(entries.values(), workers=workers), resources, tuple(points))
