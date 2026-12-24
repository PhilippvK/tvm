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

"""Join independently measured operator choices into one checked graph for replay."""

from collections import defaultdict
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Optional

from ..._schema import _Node
from ..eligibility import check_variant
from ..layouts import conversions
from ..model import VERSION, Step, Variant, _Document, _digest
from ..selection import _select, _step
from .history import Selection, _resolve
from .routing import Option, Prices, layers, placement, solve, temporary_bytes
from .spatial import SpatialBinding, spatial_binding


@dataclass(frozen=True)
class CallPick(_Node):
    """Source of the selected implementation in the extraction columns."""

    variant: str
    task: str
    record: str
    spatial: Optional[SpatialBinding]
    temporary_bytes: int


@dataclass(frozen=True)
class GraphSelection(_Document):
    """A portable decision. Native records and the extraction are rechecked on build."""

    design: str
    prices: Prices
    calls: Mapping[str, CallPick]
    charges: Mapping[str, float]
    total_us: float
    peak_bytes: int
    plan: Selection
    version: int = VERSION

    def check_runtime(self):
        """Check the selected unpinned pool on the launching thread before execution.

        The graph's parallel loops use the runtime's current pool. Native
        callers must also verify runtime.NumThreads before launching.
        """
        import tvm

        required = {
            pick.spatial.execution.threads
            for pick in self.calls.values()
            if pick.spatial and pick.spatial.im2col and pick.spatial.execution.threads > 1
        }
        if required:
            actual = tvm.get_global_func("runtime.NumThreads")()
            if required != {actual}:
                raise ValueError(f"graph expects thread pool {sorted(required)}, found {actual}")


def _costs(name, known, values):
    if values is None:
        return {}
    if isinstance(values, Mapping):
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown {name} costs: {sorted(unknown)}")
        return values
    return {key: values for key in known}


def _prices(ex, conversion_us, switch_us, workspace_bytes):
    switches = set()
    previous = set()
    report = ex.assessment.report
    for _, _, opts in layers(report, ex.study):
        now = {placement(t.execution) for _, _, t in opts}
        switches.update(a + "->" + b for a in previous for b in now if a != b)
        previous = now
    return Prices(
        _costs("conversion", set(ex.edge_tasks), conversion_us),
        _costs("switch", switches, switch_us),
        workspace_bytes,
    )


def _costed_options(ex, checked, programs, limited):
    """Reuse the normal observation, task and resource rules at single-call granularity."""
    sizes = {}
    by_task = defaultdict(list)
    for review in checked.result.trials:
        by_task[review.trial.task].append(review)
    (region,) = ex.study.regions
    calls = {c.id: c for c in ex.assessment.report.occurrences}
    evidence = {l.occurrence_id: l for l in ex.assessment.layers}
    tasks = {t.id: t for t in ex.study.tasks}
    out = {}
    for call, _, choices in layers(ex.assessment.report, ex.study):
        out[call.id] = []
        for variant, step, task in choices:
            item = replace(variant, steps=(step,))
            if any(
                check_variant(
                    ex.assessment, ex.study.snapshot.resources, region, item, tasks, calls, evidence
                )
            ):
                continue
            # Keep faster records and any slower record that needs less storage.
            # Unbounded selection only needs the fastest admissible schedule.
            rows = sorted(
                (r for r in by_task[task.id] if not r.reasons), key=lambda r: (r.cost, r.id)
            )
            least = None
            for row in rows:
                detail, cost, _ = _step(task, step, [row], identity=task.schedule == "identity")
                if cost is None:
                    continue
                key = (
                    checked.scheduled.get(detail.record, task.tir),
                    task.execution.threads,
                    task.scratch_bytes,
                    task.private_bytes,
                )
                if key not in sizes:
                    program = programs.get(detail.record, ex.tasks[task.id].dispatched[0])
                    sizes[key] = temporary_bytes(ex, task, program)
                size = sizes[key]
                if least is None or size < least:
                    out[call.id].append(
                        Option(task, variant.id, detail.record, cost, variant.priority, size)
                    )
                    least = size
                if not limited or not least:
                    break
    return out


def _project(ex, route):
    """Reuse exactly the primitives and native modules that produced the observed tasks."""
    (region,) = ex.study.regions
    variant_id = "graph.selected"
    picks = {}
    primitives = {}
    steps = []
    original = {live: k for k, live in ex.source.preserved.items()}
    for occ, opt in zip(ex.assessment.report.occurrences, route.steps):
        name = original[occ.id]
        work = ex.assessment.report.workloads[occ.workload_id]
        spatial = None
        if work.op in ("conv2d", "depthwise_conv2d"):
            spatial = spatial_binding(ex, opt.variant, name)
        picks[name] = CallPick(opt.variant, opt.task.id, opt.record, spatial, opt.temporary_bytes)
        steps.append(Step(opt.task.id, (occ.id,)))
        primitives[variant_id, occ.id] = ex._primitives[opt.variant, occ.id]
    variant = Variant(variant_id, region.id, region.interface, steps, charges=route.charges)
    views = {e.id for e in conversions(ex.assessment, region, variant, ex.study.tasks)}
    if views != {c.id for c in route.charges if c.kind == "conversion"}:
        raise ValueError("selected views disagree with the graph boundary")
    study = replace(ex.study, regions=(replace(region, fallback=None),), variants=(variant,))
    return replace(ex, study=study, _primitives=MappingProxyType(primitives)), picks


def _resolve_graph(ex, observations, database, prices):
    if not ex.independent:
        raise ValueError("extract with per_call to request independent graph choices")
    checked, programs = _resolve(ex, observations, database, "both")
    route = solve(
        ex.assessment.report,
        _costed_options(ex, checked, programs, prices.workspace_bytes is not None),
        prices,
    )
    selected, picks = _project(ex, route)
    records = {
        (call.id,): opt.record for call, opt in zip(ex.assessment.report.occurrences, route.steps)
    }
    result = _select(
        ex.assessment,
        selected.study,
        [r.trial for r in checked.result.trials],
        route_records=records,
    )
    if result.estimate.total_us != float(route.cost):
        raise ValueError("selected step and transition totals disagree")
    plan = replace(checked, result=result)
    for name, pick in picks.items():
        a = plan.assignments[name]
        if (a.task, a.record) != (pick.task, pick.record):
            raise ValueError("selected record changed")
    selection = GraphSelection(
        _digest("choices", ex.study),
        prices,
        picks,
        {c.id: c.us for c in route.charges},
        float(route.cost),
        route.peak,
        plan,
    )
    return selection, selected, programs


def select_graph(
    extraction,
    observations,
    *,
    database=None,
    conversion_us=None,
    switch_us=None,
    workspace_bytes=None,
):
    """Choose one measured implementation per original call across the whole graph.

    A scalar price applies to every eligible boundary of that kind. A mapping
    names individual conversions or placement transitions. Missing prices forbid
    those transitions. Live workspace includes produced values, cached views
    and simultaneous scratch, excluding external inputs and offline parameters.
    """
    if not extraction.independent:
        raise ValueError("extract with per_call to request independent graph choices")
    prices = _prices(extraction, conversion_us, switch_us, workspace_bytes)
    return _resolve_graph(extraction, observations, database, prices)[0]


def replay_graph(ex, selection, database):
    if selection.design != _digest("choices", ex.study) or selection.plan.source != ex.source:
        raise ValueError("stale graph design, source or target")
    current, selected, programs = _resolve_graph(
        ex, selection.plan.observations, database, selection.prices
    )
    if current != selection:
        raise ValueError("cannot reproduce saved graph choices")
    return selected, current.plan, programs
