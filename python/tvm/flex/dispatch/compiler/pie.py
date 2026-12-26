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
from .crt import CRTContraction, _geometry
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

    @property
    def per_call(self):
        result = {}
        for p in self.points:
            if p.reason is None:
                impl = Implementation(crt=CRTContraction(p.method, p.launch, p.kernel))
                result.setdefault(p.call, []).append(impl)
        return {key: tuple(values) for key, values in result.items()}


def pie_menu(report, *, workers=1, scratch_bytes=0, hardware_limit=None):
    """Enumerate both memory paths, scalar and PIE bodies, and all launch modes.

    Pass a report for the source graph. Ordinary non-contraction calls retain
    their compiler controls. Requests for unavailable points are recorded with
    a reason. The resulting profile lists only reachable kernels. Supplying a
    HW limit does not install a runtime state-saving policy.
    """
    from ...intrin import pie

    if type(workers) is not int or workers not in (1, 2):
        raise ValueError("ESP32-P4 needs one or two workers")
    resources = Resources(
        "crt", workers, scratch_bytes, {"all": (0, 1)} if workers == 2 else {}, workers == 2
    )
    entries, points = {}, []
    for call in report.occurrences:
        work = report.workloads[call.workload_id]
        if work.op not in ("conv2d", "depthwise_conv2d", "dense"):
            continue
        for method in ("direct", "local"):
            try:
                g = _geometry(work, CRTContraction(method))
            except ValueError as err:
                points.append(PIEPoint(call.id, method, 0, "c", 0, 0, None, str(err)))
                continue
            k = g.stride if g.private else g.channels
            kernels = pie.choices(k, hardware_limit=hardware_limit)
            for launch in (0, 1, 2):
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
    return PIEMenu(pie.profile(entries.values(), workers=workers), resources, tuple(points))
