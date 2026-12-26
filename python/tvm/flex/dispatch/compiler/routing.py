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

"""Exact layout routing over the live values of a fixed, topologically ordered graph."""

from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from math import prod
from itertools import accumulate
from typing import Mapping, Optional, Tuple

from tvm import DataType

from ..._schema import _Node
from ...workload import Edge
from ..layouts import Conversion, activation_inputs, logical_layouts
from ..model import Charge, Task
from .affinity import UNBOUND, Affinity, placement


class NoRoute(ValueError):
    """There is no complete path through the currently measured choices."""


class _Infeasible(ValueError):
    """This transition lacks evidence or exceeds the active memory budget."""


@dataclass(frozen=True)
class Prices(_Node):
    """Unpriced transitions are unavailable. A missing workspace cap means unbounded."""

    conversions: Mapping[str, float] = field(default_factory=dict)
    switches: Mapping[str, float] = field(default_factory=dict)
    workspace_bytes: Optional[int] = None
    affinity: Optional[Affinity] = field(default=None, metadata={"omit_none": True})

    def _check(self):
        if self.affinity and self.switches != self.affinity.prices:
            raise ValueError("transition prices disagree with the binding samples")
        if self.workspace_bytes is not None and self.workspace_bytes < 0:
            raise ValueError("negative workspace budget")
        for table in (self.conversions, self.switches):
            if any(cost <= 0 for cost in table.values()):
                raise ValueError("transition prices must be positive microseconds")


def column_switches(steps, tasks, prices):
    """Retain missing transition evidence in comparisons of complete columns."""
    previous = None
    for step in steps:
        current = placement(tasks[step.task].execution)
        if previous is not None and previous != current:
            yield _switch(prices, step.calls[0], previous, current, require_price=False)
        previous = current


def _switch(prices, name, previous, current, incoming=None, *, require_price=True):
    """Price a specific emitted bind or the final restoration exactly once."""
    switch = previous + "->" + current
    label = name + ":" + switch
    if incoming is not None:
        if previous != incoming:
            raise _Infeasible(f"incoming placement {previous} does not match {incoming}")
        return Charge(label, "switch", None, included=True)
    if require_price and switch not in prices.switches:
        raise _Infeasible(f"unpriced switch {switch}")
    return Charge(label, "switch", prices.switches.get(switch))


def _bytes(tensor):
    dtype = DataType(tensor.dtype)
    return prod(tensor.shape) * ((dtype.bits * dtype.lanes + 7) // 8)


def temporary_bytes(ex, task, program):
    """Count static TIR allocations after storage rewriting, once per executing worker.

    This is the lowered tensor payload. Conservatively sum distinct Allocate
    sites in a primitive. External inputs, constants and outputs are not
    temporary allocations. The graph frontier already owns the outputs.
    """
    import tvm
    from tvm import tir

    # For panel search the trace is a functional schedule, while private_bytes
    # is the search capacity. Count the actual activation packing allocation
    # in the replacement TIR that will be emitted for this particular record.
    placed = ex.affinity_timing and task.kernel and task.schedule in ("fixed", "panel")
    if "crt" in task.options:
        from .crt_lower import lower

        program = lower(ex, task, ex.tasks[task.id].dispatched[0])
    if placed:
        from .panel_search import panel_program
        from .parallel import fixed_program

        original = ex.tasks[task.id].dispatched[0]
        ids = task.execution.cpu_ids
        if task.schedule == "panel":
            program = panel_program(ex, task, original, ids, scheduled=program)
        else:
            program = fixed_program(ex, task, original, ids)
    with ex.target, tvm.transform.PassContext(opt_level=0, config=dict(ex.config)):
        lowered = tvm.lower(program)
    level = total = 0

    def before(node):
        nonlocal level, total
        if isinstance(node, tir.For) and node.kind == tir.ForKind.PARALLEL:
            level += 1
        if isinstance(node, tir.Allocate):
            if any(not isinstance(n, tir.IntImm) for n in node.extents):
                raise ValueError(f"{task.id} has a dynamic temporary allocation")
            dtype = DataType(node.dtype)
            size = prod(int(n) for n in node.extents) * ((dtype.bits * dtype.lanes + 7) // 8)
            total += size * (task.execution.threads if level else 1)

    def after(node):
        nonlocal level
        if isinstance(node, tir.For) and node.kind == tir.ForKind.PARALLEL:
            level -= 1

    tir.stmt_functor.ir_transform(lowered["main"].body, before, after, ["tir.For", "tir.Allocate"])
    if placed:
        return total
    declared = task.scratch_bytes + task.execution.threads * task.private_bytes
    return max(declared, total)


def layers(report, study):
    """Keep distinct physical measurement contracts per call in proposal order."""
    tasks = {task.id: task for task in study.tasks}
    uses = defaultdict(dict)
    for variant in sorted(study.variants, key=lambda v: (bool(v.control), -v.priority, v.id)):
        for step in variant.steps:
            call = step.calls[0]
            uses[call].setdefault(step.task, (variant, step, tasks[step.task]))
    return [
        (c, report.workloads[c.workload_id], tuple(uses[c.id].values())) for c in report.occurrences
    ]


def possible_views(report, study):
    """Include pairs that only arise after mixing independent extraction columns."""
    source = logical_layouts(report)
    producers = defaultdict(set)
    views = {}

    def add(edge, original, requested):
        for before in producers[edge] or (original,):
            before = before or original
            if before != requested:
                edge_view = Conversion(edge, before, requested)
                views[edge_view.id] = edge_view

    for call, work, opts in layers(report, study):
        for _, step, task in opts:
            for args in activation_inputs(call, work, task, source):
                add(*args)
            for i in range(len(work.outputs)):
                edge = Edge(step.calls[-1], i)
                spec = task.layout or task.activation
                producers[edge].add(spec.output if spec else source[edge])
    for edge in report.outputs:
        if edge in source:
            add(edge, source[edge], source[edge])
    return views


@dataclass(frozen=True)
class Option:
    task: Task
    variant: str
    record: str
    cost: Fraction
    priority: int
    temporary_bytes: int
    calls: Tuple[str, ...]
    incoming: Optional[str] = None


@dataclass(frozen=True)
class Route:
    steps: tuple = ()
    charges: tuple = ()
    cost: Fraction = Fraction()
    peak: int = 0
    priority: int = 0

    @property
    def rank(self):
        # The live set determines future storage. The peak is a feasibility
        # constraint, never an additive tie breaker.
        return (self.cost, -self.priority, tuple((o.variant, o.record) for o in self.steps))


def _boundary(edge, before, after, views, prices):
    if before == after:
        return None
    item = Conversion(edge, before, after)
    if item in views:
        return None
    if prices is not None and item.id not in prices.conversions:
        raise _Infeasible("unpriced view " + item.id)
    views.add(item)
    return Charge(
        item.id, "conversion", prices.conversions[item.id] if prices is not None else None
    )


class Frontier:
    """Retain the producer layout and the cached views until an edge's last use."""

    def __init__(self, report):
        self.report = report
        self.last = {}
        self.source = logical_layouts(report)
        self.size = {}
        born = {}
        for i, call in enumerate(report.occurrences):
            work = report.workloads[call.workload_id]
            for edge, tensor in zip(call.arguments, work.inputs):
                self.size[edge] = _bytes(tensor)
                self.last[edge] = i
            for port, out in enumerate(work.outputs):
                edge = Edge(call.id, port)
                self.size[edge] = _bytes(out)
                born[edge] = i
        n = len(report.occurrences)
        self.last.update({e: n for e in report.outputs})
        # External inputs and offline parameters are excluded. Produced values
        # and public outputs are live through their last read or return.
        delta = [0] * (n + 2)
        for e, start in born.items():
            delta[start] += self.size[e]
            delta[self.last[e] + 1] -= self.size[e]
        self.live = tuple(accumulate(delta))

    def footprint(self, steps, views):
        """Inspect one fixed serial path without supplying or inferring prices."""
        state = (frozenset(), frozenset(), None)
        path = Route()
        index = 0
        for step in steps:
            state, path = self.advance(index, None, state, path, step)
            index += len(step.calls)
        _, path = self.advance(index, None, state, path, None)
        return path.peak, {c.id: self.size[views[c.id].edge] for c in path.charges}

    def advance(self, index, prices, state, path, option):
        layouts, views, previous = state
        layouts = dict(layouts)
        views = set(views)
        charges = []
        steps = path.steps
        value = path.cost
        priority = path.priority
        scratch = 0
        live = self.live[index]
        end = index
        if option:
            call = self.report.occurrences[index]
            work = self.report.workloads[call.workload_id]
            task = option.task
            current = placement(task.execution)
            if prices is None:
                if previous and previous != current:
                    raise ValueError("unmeasured footprint requires a single placement")
            elif prices.affinity:
                if task.options.get("caller_only"):
                    if previous is None:
                        raise _Infeasible("unbound caller")
                    current = previous
                else:
                    charges.append(
                        _switch(prices, call.id, previous or UNBOUND, current, option.incoming)
                    )
            elif previous and previous != current:
                charges.append(_switch(prices, call.id, previous, current))
            for edge, original, after in activation_inputs(call, work, task, self.source):
                charges.append(_boundary(edge, layouts.get(edge, original), after, views, prices))
            end = index + len(option.calls) - 1
            edge = Edge(option.calls[-1], 0)
            if end != index:
                # The only nonconstant inputs are those of the anchor.
                # Internal accumulators are charged by the actual lowered program.
                live += self.size[edge] - self.size[Edge(call.id, 0)]
            spec = task.layout or task.activation
            if spec and self.source[edge] != spec.output:
                layouts[edge] = spec.output
            steps = steps + (option,)
            value += option.cost
            priority += option.priority
            scratch = option.temporary_bytes
            previous = current
        else:
            if prices is not None and prices.affinity and previous:
                charges.append(_switch(prices, "outputs", previous, UNBOUND))
            for edge in self.report.outputs:
                if edge in layouts:
                    charges.append(_boundary(edge, layouts[edge], self.source[edge], views, prices))
        peak = max(path.peak, live + scratch + sum(self.size[v.edge] for v in views))
        if (
            prices is not None
            and prices.workspace_bytes is not None
            and peak > prices.workspace_bytes
        ):
            raise _Infeasible("workspace exceeded")
        charges = tuple(c for c in charges if c)
        if prices is not None:
            value += sum(Fraction(str(c.us)) for c in charges if not c.included)
        next_state = (
            frozenset((e, fmt) for e, fmt in layouts.items() if self.last[e] > end),
            frozenset(v for v in views if self.last[v.edge] > end),
            previous,
        )
        return next_state, Route(steps, path.charges + charges, value, peak, priority)


def solve(report, options, prices):
    """Eliminate only histories with equivalent future costs and weaker ranks."""
    frontier = Frontier(report)
    # The next decision is after the entire covered interval. A split
    # competitor can visit the intermediate nodes while the fused route skips them.
    pending = {0: {(frozenset(), frozenset(), None): Route()}}
    for index, call in enumerate((*report.occurrences, None)):
        states = pending.pop(index, {})
        if not states:
            continue
        name = call.id if call else "outputs"
        choices = options[name] if call else [None]
        excluded = set()
        for state, path in states.items():
            for choice in choices:
                try:
                    key, candidate = frontier.advance(index, prices, state, path, choice)
                except _Infeasible as exc:
                    excluded.add(str(exc))
                    continue
                dest = index + (len(choice.calls) if choice else 1)
                next_states = pending.setdefault(dest, {})
                if key not in next_states or candidate.rank < next_states[key].rank:
                    next_states[key] = candidate
        if not pending:
            why = ", ".join(sorted(excluded)) or "no eligible measured implementation"
            raise NoRoute(f"no route at {name}: {why}")
    return min(pending[len(report.occurrences) + 1].values(), key=lambda p: p.rank)
