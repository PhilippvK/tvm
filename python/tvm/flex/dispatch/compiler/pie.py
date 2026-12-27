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

"""A finite, auditable set of P4 candidates. No measurements or registration."""

from dataclasses import dataclass
from typing import Optional, Tuple

from ..._schema import _Node
from ...target.catalog import CatalogProfile
from ..model import Resources
from .crt import CRTContraction, _geometry, qacc_geometry
from .choices import Implementation


@dataclass(frozen=True)
class PIEPoint(_Node):
    """Include excluded proposals so the denominator of a sweep stays visible."""

    call: str
    method: str
    launch: int
    mode: str
    body: int
    k: int
    kernel: Optional[str]
    reason: Optional[str]


@dataclass(frozen=True)
class PIEMenu:
    """One explicit target, runtime capacity and the corresponding per-call choices."""

    profile: CatalogProfile
    resources: Resources
    points: Tuple[PIEPoint, ...]
    qnn_calls: Tuple[str, ...] = ()
    packed_controls: bool = False

    @property
    def per_call(self):
        result = {}
        for p in self.points:
            if p.reason is None:
                pack = (
                    True if self.packed_controls and p.method == "direct" and not p.kernel else None
                )
                impl = Implementation(
                    crt=CRTContraction(p.method, p.launch, p.kernel, pack_weights=pack),
                    qnn="direct" if p.call in self.qnn_calls else None,
                )
                result.setdefault(p.call, []).append(impl)
        return {key: tuple(values) for key, values in result.items()}


def pie_menu(
    report,
    *,
    workers=1,
    scratch_bytes=0,
    hardware_limit=None,
    direct_qnn=False,
    packed_controls=False,
    qacc=False,
    qacc_reduction="update",
):
    """Enumerate both memory paths, scalar and PIE bodies, and all launch modes.

    With qacc=True, include the two full-K 16-lane mappings and account for
    the complete private accumulator and activation panel of each worker.
    Set qacc_reduction="initialize" for a fresh, write-only full-K result.
    Pass a report for the source graph. Ordinary non-contraction calls retain
    their compiler controls. Requests for unavailable points are recorded with
    a reason. The resulting profile lists only reachable kernels. Supplying a
    HW limit does not install a runtime state-saving policy.

    direct_qnn enables signed reductions with symmetric weights. Fusion is
    still an explicit per-call choice. packed_controls makes even direct
    scalar controls traverse the same offline weight rows as PIE.
    """
    from ...intrin import pie

    if type(workers) is not int or workers not in (1, 2):
        raise ValueError("ESP32-P4 needs one or two workers")
    if type(direct_qnn) is not bool or type(packed_controls) is not bool:
        raise ValueError("direct_qnn and packed_controls must be boolean")
    if type(qacc) is not bool:
        raise ValueError("qacc must be boolean")
    if qacc_reduction not in ("initialize", "update") or (not qacc and qacc_reduction != "update"):
        raise ValueError("qacc_reduction requires QACC and a recognized reduction mode")
    resources = Resources(
        "crt", workers, scratch_bytes, {"all": (0, 1)} if workers == 2 else {}, workers == 2
    )
    entries, points, qnn_calls = {}, [], []
    for call in report.occurrences:
        work = report.workloads[call.workload_id]
        if work.op not in ("conv2d", "depthwise_conv2d", "dense"):
            continue
        direct = direct_qnn and bool(work.quantization)
        if direct:
            qnn_calls.append(call.id)
        for method in ("direct", "local"):
            try:
                g = _geometry(work, CRTContraction(method), direct=direct)
            except ValueError as err:
                points.append(PIEPoint(call.id, method, 0, "c", 0, 0, None, str(err)))
                continue
            k = g.stride if g.private else g.channels
            kernels = pie.choices(k, hardware_limit=hardware_limit)
            for launch in (0, 1, 2):
                if qacc:
                    for lanes in ("channels", "positions"):
                        geom, issue = qacc_geometry(work, g, method, lanes)
                        if call.weight is None:
                            issue = "dynamic"
                        elif launch > workers:
                            issue = "capacity"
                        elif not issue and launch > geom.iterations:
                            issue = "work"
                        elif not issue and max(1, launch) * geom.private > scratch_bytes:
                            issue = "scratch"
                        entry = pie.qacc(g.reduction, lanes, reduction=qacc_reduction)
                        if not issue:
                            entries[entry.id] = entry
                        points.append(
                            PIEPoint(
                                call.id,
                                method,
                                launch,
                                "qacc_" + lanes,
                                16,
                                g.reduction,
                                entry.id,
                                issue,
                            )
                        )
                reason = None
                if call.weight is None:
                    reason = "dynamic"
                elif launch > workers:
                    reason = "capacity"
                elif launch > g.rows:
                    reason = "work"
                elif max(1, launch) * g.private > scratch_bytes:
                    reason = "scratch"
                points.append(PIEPoint(call.id, method, launch, "c", 0, k, None, reason))
                if not g.private and g.depthwise:
                    reason = reason or "depthwise"
                elif not g.private and g.channels % 16:
                    reason = reason or "channel"
                for variant in kernels:
                    issue = reason or variant.reason
                    key = variant.entry.id if variant.entry else None
                    if issue is None:
                        entries[key] = variant.entry
                    points.append(
                        PIEPoint(call.id, method, launch, variant.mode, variant.body, k, key, issue)
                    )
    return PIEMenu(
        pie.profile(entries.values(), workers=workers),
        resources,
        tuple(points),
        tuple(qnn_calls),
        packed_controls,
    )
