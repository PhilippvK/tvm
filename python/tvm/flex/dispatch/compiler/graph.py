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
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

from ..._schema import _Node
from ...target.execution import ExecutionPlan
from ..eligibility import check_variant
from ..layouts import conversions
from ..model import VERSION, Step, Variant, _Document, _digest
from ..selection import _select, _step
from .affinity import Affinity, Transition, placement
from .history import Selection, _resolve
from .crt import CRTContraction
from .routing import Option, Prices, layers, solve, temporary_bytes
from .spatial import SpatialBinding, spatial_binding


@dataclass(frozen=True)
class CallPick(_Node):
    """Source of the selected implementation in the extraction columns."""

    variant: str
    task: str
    record: str
    spatial: Optional[SpatialBinding]
    temporary_bytes: int
    execution: Optional[ExecutionPlan] = field(default=None, metadata={"omit_none": True})
    covered: Optional[Tuple[str, ...]] = field(default=None, metadata={"omit_none": True})
    crt: Optional[CRTContraction] = field(default=None, metadata={"omit_none": True})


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
        """Check pool capacity on the launching thread before execution.

        The graph's parallel loops use the runtime's current pool. Native
        callers must also verify runtime.NumThreads before launching.
        """
        import tvm

        if self.prices.affinity:
            needed = max(pick.execution.threads for pick in self.calls.values())
            actual = tvm.get_global_func("runtime.NumThreads")()
            if needed > actual:
                raise ValueError(f"graph expects at least {needed} workers, found {actual}")
        required = {
            pick.spatial.execution.threads
            for pick in self.calls.values()
            if pick.spatial and pick.spatial.im2col and pick.spatial.execution.threads > 1
        }
        if required and not self.prices.affinity:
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


def _prices(ex, conversion_us, switch_us, workspace_bytes, transitions=None):
    if ex.affinity_timing:
        if switch_us is not None:
            raise ValueError("use measured transitions instead of switch_us for a placed graph")
        if conversion_us is not None and not isinstance(conversion_us, Mapping):
            raise ValueError(
                "price inserted conversions by edge ID and use operator observations for explicit casts and transposes"
            )
        rows = () if transitions is None else tuple(transitions)
        if not all(isinstance(row, Transition) for row in rows):
            raise ValueError("expected Transition observations")
        affinity = Affinity(ex.affinity_timing, sorted(rows, key=lambda r: r.key))
        conversions = _costs("conversion", set(ex.edge_tasks), conversion_us)
        return Prices(conversions, affinity.prices, workspace_bytes, affinity)
    if transitions is not None:
        raise ValueError("measured affinity transitions require a placed graph")
    switches = set()
    incoming = defaultdict(set)
    report = ex.assessment.report
    for i, (_, _, opts) in enumerate(layers(report, ex.study)):
        for _, step, task in opts:
            current = placement(task.execution)
            switches.update(a + "->" + current for a in incoming[i] if a != current)
            incoming[i + len(step.calls)].add(current)
    return Prices(
        _costs("conversion", set(ex.edge_tasks), conversion_us),
        _costs("switch", switches, switch_us),
        workspace_bytes,
    )


def _costed_options(ex, checked, programs, limited):
    """Reuse the normal observation, task and resource rules at invocation granularity."""
    sizes = {}
    incoming = {o.id: o.incoming for o in checked.observations}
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
            if variant.control and checked.result.baseline not in ("both", variant.control):
                continue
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
            # A cheap inclusive observation from another predecessor cannot
            # dominate a slower one that applies to the current path.
            least = {}
            for row in rows:
                source = incoming[row.id]
                if source in least and (not limited or least[source] == 0):
                    continue
                detail, cost, _ = _step(task, step, [row], identity=task.schedule == "identity")
                if cost is None:
                    continue
                key = (
                    task.digest
                    if "crt" in task.options
                    else checked.scheduled.get(detail.record, task.tir),
                    task.execution.threads,
                    task.scratch_bytes,
                    task.private_bytes,
                )
                if key not in sizes:
                    program = programs.get(detail.record, ex.tasks[task.id].dispatched[0])
                    sizes[key] = temporary_bytes(ex, task, program)
                size = sizes[key]
                if source not in least or size < least[source]:
                    out[call.id].append(
                        Option(
                            task,
                            variant.id,
                            detail.record,
                            cost,
                            variant.priority,
                            size,
                            step.calls,
                            source,
                        )
                    )
                    least[source] = size
                if not ex.affinity_timing and (not limited or not least[source]):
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
    report = ex.assessment.report
    calls = {c.id: c for c in report.occurrences}
    for opt in route.steps:
        anchor = opt.calls[0]
        covered = tuple(original[c] for c in opt.calls) if len(opt.calls) > 1 else None
        for cid in opt.calls:
            name = original[cid]
            work = report.workloads[calls[cid].workload_id]
            spatial = None
            if work.op in ("conv2d", "depthwise_conv2d"):
                spatial = spatial_binding(ex, opt.variant, name)
            picks[name] = CallPick(
                opt.variant,
                opt.task.id,
                opt.record,
                spatial,
                opt.temporary_bytes if cid == anchor else 0,
                opt.task.execution if ex.affinity_timing or "crt" in opt.task.options else None,
                covered,
                CRTContraction(**opt.task.options["crt"]) if "crt" in opt.task.options else None,
            )
        steps.append(Step(opt.task.id, opt.calls))
        primitives[variant_id, anchor] = ex._primitives[opt.variant, anchor]
    variant = Variant(variant_id, region.id, region.interface, steps, charges=route.charges)
    views = {e.id for e in conversions(ex.assessment, region, variant, ex.study.tasks)}
    if views != {c.id for c in route.charges if c.kind == "conversion"}:
        raise ValueError("selected views disagree with the graph boundary")
    study = replace(ex.study, regions=(replace(region, fallback=None),), variants=(variant,))
    return replace(ex, study=study, _primitives=MappingProxyType(primitives)), picks


def _resolve_graph(ex, observations, database, prices, baseline):
    if not ex.independent:
        raise ValueError("extract with per_call to request independent graph choices")
    if any("spatial_graph" in task.options for task in ex.study.tasks):
        raise ValueError("spatial graphs with serial companions require fixed assignment replay")
    if any("crt_residual" in task.options for task in ex.study.tasks):
        raise ValueError("residual DAGs require fixed build_crt_candidate replay")
    if (ex.deployment is not None) != (prices.affinity is not None):
        raise ValueError("stale placement timing contract")
    if prices.affinity:
        _costs("conversion", set(ex.edge_tasks), prices.conversions)
        prices.affinity.validate(ex, layers(ex.assessment.report, ex.study))
    checked, programs = _resolve(ex, observations, database, baseline)
    return _choose_verified(ex, checked, programs, prices)


def _choose_verified(ex, checked, programs, prices):
    """Reuse the checked trials and schedules in a planner's incremental report."""
    route = solve(
        ex.assessment.report,
        _costed_options(ex, checked, programs, prices.workspace_bytes is not None),
        prices,
    )
    selected, picks = _project(ex, route)
    records = {opt.calls: opt.record for opt in route.steps}
    result = _select(
        ex.assessment,
        selected.study,
        [r.trial for r in checked.result.trials],
        baseline=checked.result.baseline,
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
        {c.id: c.us for c in route.charges if not c.included},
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
    transitions=None,
    baseline="both",
):
    """Choose one measured implementation per original call across the whole graph.

    The baseline enables the default, trivial, or both controls even when
    observations for all controls are available.

    Without a deployment, a scalar price applies to every eligible boundary. A mapping
    names individual conversions or placement transitions. Missing prices forbid
    those transitions. Live workspace includes produced values, cached views
    and simultaneous scratch, excluding external inputs and offline parameters.

    For a deployed chain, supply observe_transition results. Price an inserted
    serial layout conversion by its exact edge ID. Explicit Relay casts and
    transposes instead require their own operator observations. Separate operator
    times require a price for each bind, including entry and same-group binds.
    Inclusive records must match their predecessor. Both require a final reset.
    database may be a list of local history paths, e.g. one per placement and seed.
    """
    if not extraction.independent:
        raise ValueError("extract with per_call to request independent graph choices")
    prices = _prices(extraction, conversion_us, switch_us, workspace_bytes, transitions)
    return _resolve_graph(extraction, observations, database, prices, baseline)[0]


def replay_graph(ex, selection, database):
    if selection.design != _digest("choices", ex.study) or selection.plan.source != ex.source:
        raise ValueError("stale graph design, source or target")
    current, selected, programs = _resolve_graph(
        ex, selection.plan.observations, database, selection.prices, selection.plan.result.baseline
    )
    if current != selection:
        raise ValueError("cannot reproduce saved graph choices")
    return selected, current.plan, programs
