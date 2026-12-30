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

"""Build a fixed path prior to timing without manufacturing observations."""

from dataclasses import replace
from typing import Mapping


def build_candidate(
    ex, tasks, name, mod_name, *, crt_schedules=None, residual_providers=None, convolutions=None
):
    """Check all calls and edges again before installing any fixed implementation."""
    from types import MappingProxyType
    from ..eligibility import check_variant
    from ..layouts import conversions
    from ..model import Charge, Variant
    from .build import build_default
    from .routing import layers

    if not isinstance(tasks, Mapping) or set(tasks) != set(ex.source.preserved):
        raise ValueError("supply exactly one fixed task for each preserved call")
    ex.study.validate(ex.assessment)
    (region,) = ex.study.regions
    report = ex.assessment.report
    steps, bodies = [], {}
    source = {v: k for k, v in ex.source.preserved.items()}
    covered = set()
    for call, _, options in layers(report, ex.study):
        if call.id in covered:
            continue
        key = tasks[source[call.id]]
        found = [
            (v, s)
            for v, s, t in options
            if t.id == key and t.schedule == "fixed" and not t.use_meta_schedule
        ]
        if len(found) != 1:
            raise ValueError(f"unknown fixed task {key} at {source[call.id]}")
        opt, step = found[0]
        if opt.blocked or step.calls[0] != call.id:
            raise ValueError(f"ineligible task {key}")
        if any(tasks[source[member]] != key for member in step.calls[1:]):
            raise ValueError("inconsistent fixed task for fused calls")
        covered.update(step.calls)
        steps.append(step)
        bodies[name, call.id] = ex._primitives[opt.id, call.id]
    # A closed join may span another independent producer. Schedule by the
    # position of each step's result, even if its first input was visited earlier.
    order = {call.id: i for i, call in enumerate(report.occurrences)}
    steps.sort(key=lambda step: order[step.calls[-1]])
    proposal = Variant(name, region.id, region.interface, steps)
    issues = tuple(
        check_variant(
            ex.assessment,
            ex.study.snapshot.resources,
            region,
            proposal,
            {t.id: t for t in ex.study.tasks},
            {c.id: c for c in report.occurrences},
            {l.occurrence_id: l for l in ex.assessment.layers},
        )
    )
    if issues:
        raise ValueError("invalid fixed candidate: " + ", ".join(issues))
    edges = conversions(ex.assessment, region, proposal, ex.study.tasks)
    proposal = replace(proposal, charges=tuple(Charge(e.id, "conversion", None) for e in edges))
    study = replace(
        ex.study, regions=(replace(region, fallback=proposal.id),), variants=(proposal,)
    )
    selected = replace(ex, study=study, _primitives=MappingProxyType(bodies))
    if convolutions is not None:
        from .build import _build

        anchors = {source[s.calls[0]]: s.task for s in steps}
        if (
            crt_schedules is not None
            or not convolutions
            or any(anchors.get(k) != p.task for k, (p, _) in convolutions.items())
        ):
            raise ValueError("invalid native convolution assignments")
        return _build(selected, None, {}, mod_name, convolutions=convolutions)
    if crt_schedules is not None:
        from .build import _build

        contractions = {t.id for t in study.tasks if "crt" in t.options}
        required = {source[s.calls[0]] for s in steps if s.task in contractions}
        joins = {t.id for t in study.tasks if "crt_residual" in t.options}
        optional = {source[s.calls[0]] for s in steps if s.task in joins}
        if (
            not isinstance(crt_schedules, Mapping)
            or not crt_schedules
            or not required <= set(crt_schedules) <= required | optional
        ):
            raise ValueError("supply one native CRT schedule per selected contraction")
        return _build(
            selected,
            None,
            {},
            mod_name,
            crt_schedules=crt_schedules,
            residual_providers=residual_providers,
        )
    return build_default(selected, mod_name=mod_name)
