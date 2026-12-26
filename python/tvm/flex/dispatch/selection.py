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

"""Pure selection over disjoint regions and explicit, complete alternatives."""

from collections import defaultdict
from dataclasses import replace
from fractions import Fraction

from .eligibility import check_edges, check_variant
from .model import CONTROLS, _digest
from .records import review
from .result import Assignment, Counts, Decision, Estimate, Result, Row, StepCost


def _number(value):
    try:
        return float(value) if value is not None else None
    except OverflowError as error:
        raise ValueError("aggregate cost exceeds finite microsecond range") from error


def _charges(charges):
    known = Fraction()
    missing = []
    for edge in charges:
        if edge.included:
            continue
        if edge.us is None:
            missing.append(f"edge:{edge.id}")
        else:
            known += Fraction(str(edge.us)) * edge.count
    return known, missing


def _step(task, step, reviews, *, identity, required=None):
    # A trace may be valid for a search alternative and still violate a control.
    valid = [r for r in reviews if not r.reasons]
    excluded = tuple(r.id for r in valid if identity and r.trial.trace != ("EnterPostproc",))
    if excluded:
        valid = [r for r in valid if r.trial.trace == ("EnterPostproc",)]
    if required is not None:
        valid = [r for r in valid if r.id == required]
    best = min(valid, key=lambda r: (r.cost, r.id), default=None)
    issues = []
    cost = None
    if best is None:
        issues = [reason for r in reviews for reason in r.reasons]
        if excluded:
            issues.append("nontrivial_trace")
        if not issues:
            issues.append("missing_record")
    elif not task.launch_included and task.launch_us is None:
        issues = ["launch_cost"]
    else:
        extra = 0 if task.launch_included else Fraction(str(task.launch_us))
        cost = (best.cost + extra) * step.count
    detail = StepCost(
        task.id,
        step.count,
        best.id if best else None,
        best.mean_us if best else None,
        _number(cost),
        sum(len(r.trial.samples) for r in reviews),
        sum(r.failures for r in reviews),
        len(reviews),
        sum(bool(r.reasons) for r in reviews),
        excluded,
    )
    return detail, cost, issues


def _row(variant, tasks, by_task, blocked, controls, route_records=None):
    cost, missing = _charges(variant.charges)
    details = []
    for step in variant.steps:
        detail, amount, issues = _step(
            tasks[step.task],
            step,
            by_task[step.task],
            identity=variant.control == "trivial",
            required=route_records[step.calls] if route_records is not None else None,
        )
        details.append(detail)
        missing.extend(issues)
        if amount is not None:
            cost += amount
    if blocked:
        status = "ineligible"
    elif variant.control and variant.control not in controls:
        status = "disabled"
    elif missing:
        status = "unmeasured"
    else:
        status = "measured"
    if status != "measured":
        cost = None
    row = Row(
        variant.id, status, _number(cost), tuple(details), tuple(sorted(set(blocked + missing)))
    )
    return row, cost


def _winner(variants, costs):
    ranked = sorted(
        (v for v in variants if costs[v.id] is not None),
        key=lambda v: (costs[v.id], -v.priority, v.id),
    )
    if not ranked:
        return None, "unresolved"
    first = ranked[0]
    reason = "lowest cost"
    if len(ranked) > 1 and costs[first.id] == costs[ranked[1].id]:
        reason = "priority" if first.priority != ranked[1].priority else "stable id"
    return first, reason


def _decide(region, variants, rows, costs):
    first, reason = _winner(variants, costs)
    result = []
    fallback = None
    for v, row in zip(variants, rows):
        if row.status == "measured":
            if v == first:
                status = "selected"
            elif costs[v.id] == costs[first.id]:
                status = "tie_priority" if first.priority != v.priority else "tie_id"
            else:
                status = "higher_cost"
            row = replace(row, status=status)
        elif first is None and v.id == region.fallback and row.status == "unmeasured":
            # Never recommend a known bad executable as an untimed fallback.
            if not set(row.reasons).intersection(("launch", "correctness", "replay")):
                fallback = v.id
        result.append(row)
    cost = costs[first.id] * region.executions if first else None
    return Decision(
        region.id, first.id if first else None, fallback, reason, _number(cost), tuple(result)
    )


def _estimate(study, winners, costs):
    total, unresolved = _charges(study.shared)
    for region in study.regions:
        name = winners.get(region.id)
        if name is None or costs[name] is None:
            unresolved.append(region.id)
        else:
            total += costs[name] * region.executions
    known = _number(total)
    return Estimate(None if unresolved else known, known, tuple(unresolved))


def _assignments(study, decisions, calls, layers, tasks):
    """Retain the actual source and transformation, independently of timing reuse."""
    owners = {name: region.id for region in study.regions for name in region.calls}
    selected = {}
    variants = {v.id: v for v in study.variants}
    for decision in decisions:
        if decision.winner is None:
            continue
        variant = variants[decision.winner]
        row = next(r for r in decision.candidates if r.id == variant.id)
        for step, detail in zip(variant.steps, row.steps):
            for name in step.calls:
                selected[name] = (variant.id, step.task, detail.record)

    result = {}
    for name, call in calls.items():
        variant, task, record = selected.get(name, (None, None, None))
        weight = call.weight.constant_id if call.weight else None
        key = None
        if task and tasks[task].packing and weight is not None:
            contract = tasks[task]
            shifts = ()
            if contract.kernel:
                match = next(
                    c for c in layers[name].candidates if c.kernel_id == contract.kernel.id
                )
                shifts = match.shifts
            key = _digest(
                "packed-weight",
                {
                    "constant": weight,
                    "view": call.workload_id,
                    "task": contract.digest,
                    "shifts": shifts,
                },
            )
        result[name] = Assignment(
            owners[name], call.workload_id, weight, variant, task, record, key
        )
    return result


def select(assessment, study, trials, *, baseline="both"):
    """Choose one measured alternative per fixed region and retain every competing row.

    An untimed fallback can be looked up explicitly. It never completes the serial estimate.
    Observations and context counts are global, even when multiple rows share a task.
    """
    return _select(assessment, study, trials, baseline=baseline)


def _select(assessment, study, trials, *, baseline="both", route_records=None):
    """A graph projection can require a smaller schedule for a specific step."""
    if baseline not in (*CONTROLS, "both"):
        raise ValueError(f"unknown baseline {baseline!r}")
    study.validate(assessment)
    controls = CONTROLS if baseline == "both" else (baseline,)
    reviews = review(study, trials)
    by_task = defaultdict(list)
    for record in reviews:
        by_task[record.trial.task].append(record)
    by_region = defaultdict(list)
    for variant in study.variants:
        by_region[variant.region].append(variant)
    edges = check_edges(assessment, study, by_region)
    calls = {c.id: c for c in assessment.report.occurrences}
    layers = {layer.occurrence_id: layer for layer in assessment.layers}
    tasks = {t.id: t for t in study.tasks}
    comparisons = {label: {} for label in controls}
    decisions = []
    costs = {}
    eligible = measured = 0
    for region in study.regions:
        rows = []
        for variant in by_region[region.id]:
            blocked = list(
                check_variant(
                    assessment, study.snapshot.resources, region, variant, tasks, calls, layers
                )
            )
            blocked.extend(edges[variant.id])
            row, costs[variant.id] = _row(variant, tasks, by_task, blocked, controls, route_records)
            rows.append(row)
            eligible += row.status in ("measured", "unmeasured")
            measured += row.status == "measured"
            if variant.control in controls:
                comparisons[variant.control][region.id] = variant.id
        decisions.append(_decide(region, by_region[region.id], rows, costs))
    winners = {r.id: r.winner for r in decisions}
    selected = [v for v in study.variants if v.id == winners[v.region]]
    counts = Counts(
        len(calls),
        len(decisions),
        sum(r.executions for r in study.regions),
        len(tasks),
        len(study.variants),
        eligible,
        measured,
        len({t.trial.context for t in reviews}),
        len(reviews),
    )
    return Result(
        study,
        assessment.resolution.to_dict(),
        baseline,
        reviews,
        tuple(decisions),
        _assignments(study, decisions, calls, layers, tasks),
        _estimate(study, winners, costs),
        {k: _estimate(study, v, costs) for k, v in comparisons.items()},
        counts,
        sum(t.trial.compile_us for t in reviews),
        sum(t.trial.tuning_us for t in reviews),
        sum(v.packing_us for v in selected),
        sum(v.storage_bytes for v in selected),
    )
