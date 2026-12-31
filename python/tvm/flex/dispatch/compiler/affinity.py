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

"""Physical placement contracts for a statically ordered dense chain."""

from dataclasses import dataclass
from typing import Tuple

from ..._schema import _Node
from ..model import VERSION, _Document, _digest, _required, _unique
from ..records import valid_durations_us
from .parallel import group_plan


UNBOUND = "unbound"


def placement(plan):
    """The worker group, width and ordered IDs in a physical dispatch contract."""
    ids = ",".join(map(str, plan.cpu_ids)) if plan.cpu_ids is not None else "*"
    return f"{plan.group}/{plan.threads}/{ids}"


def _endpoint(ex, task_id):
    if task_id is None:
        return UNBOUND
    task = next((t for t in ex.study.tasks if t.id == task_id), None)
    if task is None:
        raise ValueError(f"unknown placement task {task_id!r}")
    if task.options.get("caller_only"):
        raise ValueError("a caller-only conversion leaves the binding unchanged")
    return placement(task.execution)


def incoming_key(ex, task, incoming):
    """Qualify an inclusive duration with the exact preceding worker group."""
    if ex.affinity_timing == "inclusive" and not task.options.get("caller_only"):
        if incoming is None:
            raise ValueError("inclusive operator timing requires an incoming task or UNBOUND")
        return UNBOUND if incoming == UNBOUND else _endpoint(ex, incoming)
    if incoming is not None:
        raise ValueError("incoming placement requires an inclusive bind observation")
    return None


@dataclass(frozen=True)
class Transition(_Document):
    """One verified directed binding or reset. Repeats use the native seconds unit."""

    id: str
    design: str
    before: str
    after: str
    run_secs: Tuple[float, ...]
    affinity_ok: bool
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "id", "design", "before", "after")
        if not self.affinity_ok:
            raise ValueError("verified worker affinity required")
        if self.before == self.after == UNBOUND:
            raise ValueError("no worker group to reset")
        if not self.run_secs or len(tuple(valid_durations_us(self.run_secs, "s"))) != len(
            self.run_secs
        ):
            raise ValueError("expected successful, positive transition samples")

    @property
    def key(self):
        return self.before + "->" + self.after

    @property
    def us(self):
        return float(sum(valid_durations_us(self.run_secs, "s")) / len(self.run_secs))


def observe_transition(extraction, before, after, *, run_secs, affinity_ok, trial_id=None):
    """Bind verified timings to two task IDs. None identifies the original pool.

    Each call to BindCPUGroup incurs work, including a rebind to the same CPUs.
    In inclusive mode the native operator already pays for that call. Only the
    final reset remains outside the operator measurement.
    """
    if not extraction.affinity_timing:
        raise ValueError("expected a placed graph")
    if extraction.affinity_timing == "inclusive" and after is not None:
        raise ValueError("inclusive observations already account for binding")
    src = _endpoint(extraction, before)
    dst = _endpoint(extraction, after)
    design = _digest("choices", extraction.study)
    samples = tuple(run_secs)
    if trial_id is None:
        trial_id = "bind." + _digest("transition", (design, src, dst, samples))[:24]
    return Transition(trial_id, design, src, dst, samples, affinity_ok)


@dataclass(frozen=True)
class Affinity(_Node):
    """Raw evidence sufficient to rederive the directed prices on replay."""

    timing: str
    transitions: Tuple[Transition, ...]

    def _check(self):
        if self.timing not in ("separate", "inclusive"):
            raise ValueError("unknown affinity timing")
        _unique((r.key for r in self.transitions), "transition")
        _unique((r.id for r in self.transitions), "transition ID")
        if self.timing == "inclusive" and any(r.after != UNBOUND for r in self.transitions):
            raise ValueError("inclusive binding cannot be charged separately")

    @property
    def prices(self):
        return {r.key: r.us for r in self.transitions}

    def validate(self, ex, layers):
        """Keep only transitions possible in the actual order of binding calls."""
        if self.timing != ex.affinity_timing or any(
            t.options.get("affinity_timing") != self.timing for t in ex.study.tasks
        ):
            raise ValueError("stale affinity timing")
        design = _digest("choices", ex.study)
        if any(r.design != design for r in self.transitions):
            raise ValueError("stale transition evidence")
        pairs = set()
        previous = {UNBOUND}
        for _, _, options in layers:
            now = {
                placement(t.execution) for _, _, t in options if not t.options.get("caller_only")
            }
            if now:
                pairs.update((a, b) for a in previous for b in now)
                previous = now
        pairs.update((a, UNBOUND) for a in previous)
        if any((r.before, r.after) not in pairs for r in self.transitions):
            raise ValueError("unknown placement transition")


def check_placement(assessment, specs, resources, *, spatial=False):
    """Return whether a spatial graph needs serial companions beyond a linear chain.

    A binding follows the executing thread pool. Preserve the executor order
    across both branches of a fork and through residual joins.
    """
    from .choices import Implementation

    state = assessment.resolution
    report = assessment.report
    ((region, columns),) = specs
    caller = resources.topology["all"][0]
    calls = {c.id: c for c in report.occurrences}
    previous = None
    requested = False
    extended = False
    anchor = "conv2d" if spatial else "dense"
    for name, implementations in zip(region.calls, zip(*(c.implementations for c in columns))):
        call = calls[name]
        work = report.workloads[call.workload_id]
        op = work.op
        if previous is None and op != anchor:
            raise ValueError(f"placement requires a {anchor} binding at chain entry")
        if op not in (anchor, "cast", "transpose") or (
            previous is not None and (not call.arguments or call.arguments[0].source != previous)
        ):
            if not spatial:
                raise ValueError(
                    f"placement requires one connected {anchor} chain with explicit conversions"
                )
            extended = True
        if spatial and not work.supported:
            raise ValueError(f"unsupported operation in spatial placement at {name}")
        for column, impl in zip(columns, implementations):
            if spatial and op != anchor and impl != Implementation():
                raise ValueError(f"{name} requires the default serial caller implementation")
            if (
                impl.layout
                or impl.im2col
                or impl.activation
                or impl.qnn
                or (impl.fuse and not impl.patch)
            ):
                raise ValueError("use a panel descriptor for placed computations")
            if impl.patch:
                if not spatial or op != anchor:
                    raise ValueError("patch placement requires a convolution")
                layout = impl.patch.layout
                if previous is None and layout and layout.data != work.attributes["data_layout"]:
                    raise ValueError("an initial layout conversion has no bound caller")
                key = impl.patch.kernel
            elif impl.kernel:
                if spatial or op != anchor:
                    raise ValueError("only dense panels support direct kernel placement")
                key = impl.kernel
            else:
                continue
            entry = state.profile.catalog.get(key)
            if not entry.is_panel and not (spatial and entry.native and impl.patch):
                raise ValueError("placement requires native panels")
            if impl.cpu_ids and impl.cpu_ids[0] != caller:
                raise ValueError("all panels must share the same caller CPU")
            plan = group_plan(state, resources, key, impl.cpu_ids)
            if plan.cpu_ids[0] != caller:
                raise ValueError("all panels must share the same caller CPU")
            requested |= not column.control
        previous = name
    if not requested:
        raise ValueError(f"expected at least one requested {anchor} panel")
    return extended


def check_lowered(ex, factory):
    """Match the predicted binding sequence to executor order and generated TIR."""
    from tvm import tir

    report = ex.assessment.report
    tasks = {t.id: t for t in ex.study.tasks}
    invocations = factory.flex_manifest.invocations
    expanded = []
    for row in invocations:
        if row.call is None:
            continue
        task = tasks[row.task]
        if bool(row.covered) != ("fusion" in task.options):
            raise ValueError("unexpected placement graph coverage")
        expanded.extend(ex.source.preserved.get(name) for name in (row.covered or (row.call,)))
    if tuple(expanded) != tuple(c.id for c in report.occurrences):
        raise ValueError("executor reordered the placement graph")
    calls = {c.id: c for c in report.occurrences}
    active = None
    seen = set()

    def serial(node):
        if (
            isinstance(node, tir.For)
            and node.kind in (tir.ForKind.PARALLEL, tir.ForKind.THREAD_BINDING)
        ) or (isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent"):
            raise ValueError("caller-only work must be serial")

    for row in invocations:
        (prim,) = factory.function_metadata[row.symbol].tir_primfuncs.values()
        actual = tuple(map(int, prim.attrs.get("tir.cpu_affinity", ())))
        if row.call is None:
            # The executor audit already verifies the exact input and consumer edges.
            if row.task not in ex.edge_tasks or row.task in seen or actual or not active:
                raise ValueError(f"unexpected placed conversion {row.task}")
            tir.stmt_functor.post_order_visit(prim.body, serial)
            seen.add(row.task)
            continue
        call = calls[ex.source.preserved[row.call]]
        op = report.workloads[call.workload_id].op
        task = tasks[row.task]
        cpus = task.execution.cpu_ids
        if op in ("cast", "transpose") or (task.options.get("spatial_graph") and op != "conv2d"):
            if (
                not task.options.get("caller_only")
                or task.kernel
                or actual
                or not active
                or cpus != active[:1]
            ):
                raise ValueError(f"unexpected caller affinity for {row.call}")
            tir.stmt_functor.post_order_visit(prim.body, serial)
        elif op not in ("dense", "conv2d") or task.options.get("caller_only") or actual != cpus:
            raise ValueError(f"unexpected worker binding for {row.call}")
        else:
            active = actual
