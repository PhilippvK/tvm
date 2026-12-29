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

"""Join a versioned evidence manifest to native, read-only MetaSchedule history."""

from dataclasses import dataclass, field, replace
from os import PathLike
from typing import Mapping, Optional, Tuple

import tvm
from tvm import meta_schedule as ms, tir
from tvm.meta_schedule.database.records import Record, read_records

from ..model import VERSION, Trial, _Document, _digest, _unique
from ..records import review
from ..result import Result
from ..selection import select as _select
from .affinity import incoming_key
from .extraction import _tir_digest
from .kernel import checked_binding, lower_replayed_tile
from .spatial import patch_schedule
from .source import SourceMap


@dataclass(frozen=True)
class Observation(_Document):
    """The native reference is content-addressed. Only a fixed control may omit it."""

    trial: Trial
    native: Optional[str]
    version: int = VERSION
    incoming: Optional[str] = field(default=None, metadata={"omit_none": True})

    @property
    def id(self):
        return self.trial.id


@dataclass(frozen=True)
class Selection(_Document):
    """Portable evidence and assignments. The caller retains its own native database."""

    source: SourceMap
    observations: Tuple[Observation, ...]
    result: Result
    errors: Mapping[str, Tuple[str, ...]]
    scheduled: Mapping[str, str]
    version: int = VERSION

    @property
    def assignments(self):
        """Join the normalized study to the original source namespace."""
        return {name: self.result.assignments[live] for name, live in self.source.preserved.items()}


def _trace_value(value):
    # The fork exports T.bool instruction flags as 0/1 through the Python FFI
    # and as true/false in the native JSON writer.
    if isinstance(value, list):
        return [_trace_value(x) for x in value]
    return int(value) if isinstance(value, bool) else value


def _reference(record):
    payload = record.payload if isinstance(record, Record) else record.as_json()
    trace, samples, *contract = payload
    samples = None if samples is None else [float(x) for x in samples]
    return _digest(
        "native", (_tir_digest(record.workload.mod), _trace_value(trace), samples, contract)
    )


def _labels(record):
    return tuple(str(inst.kind.name) for inst in record.trace.insts)


def _samples(record):
    return tuple(float(x) for x in record.run_secs) if record.run_secs is not None else ()


def observe(
    extraction,
    task_id,
    record=None,
    *,
    run_secs=None,
    correct,
    launch_ok,
    trial_id=None,
    context=None,
    features=None,
    compile_us=0,
    tuning_us=0,
    incoming=None,
):
    """Bind external correctness evidence to a native record or the fixed TOPI baseline.

    This operation neither measures nor accepts the record. Selection replays the
    native trace and independently compares its task, argument and target evidence.
    An inclusive placement observation must name the previous binding task
    (or UNBOUND at graph entry). Omit incoming for a caller-only conversion.
    """
    task = next((t for t in extraction.study.tasks if t.id == task_id), None)
    if task is None:
        raise ValueError(f"unknown task {task_id}")
    if task.use_meta_schedule:
        if record is None or run_secs is not None:
            raise ValueError("a scheduled task requires the native record and its own repeats")
        ref, trace, samples = _reference(record), _labels(record), _samples(record)
    else:
        if record is not None or run_secs is None:
            raise ValueError("a fixed control requires run_secs without a history record")
        ref, trace, samples = None, ("FixedTOPI",), tuple(run_secs)
    incoming = incoming_key(extraction, task, incoming)
    if trial_id is None:
        identity = (task_id, ref, samples)
        if incoming is not None:
            identity += (incoming,)
        trial_id = "obs." + _digest("observation", identity)[:24]
    if context is None:
        context = (
            task.space
            if extraction.generation is not None and task_id in extraction.search_tasks
            else task_id
        )
    trial = Trial(
        id=trial_id,
        task=task_id,
        task_digest=task.digest,
        snapshot=extraction.study.snapshot,
        context=context,
        trace=trace,
        placement=task.execution,
        correct=correct,
        replayed=False,
        launch_ok=launch_ok,
        unit="s",
        samples=samples,
        features=features,
        compile_us=compile_us,
        tuning_us=tuning_us,
    )
    return Observation(trial, ref, incoming=incoming)


def _read(database, observations):
    needed = {o.native for o in observations if o.native is not None}
    rows, records = {}, {}
    if database is None or not needed:
        return rows, records
    if isinstance(database, ms.database.Database):
        # The default native query would truncate to top-1 before target filtering.
        for record in database.get_all_tuning_records():
            ref = _reference(record)
            if ref in needed:
                rows[ref] = Record(record.workload, record.as_json(), ref)
                records[ref] = record
    else:
        # Histories can remain separate by physical contract and seed. Never
        # open a writable JSONDatabase or merge by top-1 workload performance.
        sources = database if isinstance(database, (tuple, list)) else (database,)
        if not sources or any(
            not isinstance(path, (str, PathLike)) or "://" in str(path) for path in sources
        ):
            raise ValueError("expected local database paths")
        for path in sources:
            for row in read_records(path):
                ref = _reference(row)
                if ref in needed:
                    rows[ref] = row
    return rows, records


def _admitted(ex, task, record):
    if not ex.llvm_admissions or record is None:
        return None
    trace = _digest("budget.trace", _trace_value(record.trace))
    return ex.llvm_admissions.get((task.id, trace))


def _issues(ex, task, observation, record, group):
    trial = observation.trial
    needs_binding = ex.affinity_timing == "inclusive" and not task.options.get("caller_only")
    if (observation.incoming is not None) != needs_binding:
        yield "incoming_placement"
    if not task.use_meta_schedule:
        if observation.native or trial.trace != ("FixedTOPI",):
            yield "unexpected_history"
        return
    if record is None:
        yield "missing_native_record"
        return
    mod = ex.tasks[task.id].dispatched[0]
    native = mod
    if ex.generation is not None and group is None and task.schedule != "identity":
        yield "generator_excluded"
    if group is not None:
        if trial.context != group.id:
            yield "generator_context"
        native = ex.tasks[group.tasks[0]].dispatched[0]
    elif any(
        inst[0] == "Annotate" and inst[2] == ["flex.generator"] for inst in record.instructions
    ):
        yield "generator_context"
    if not tvm.ir.structural_equal(record.workload.mod, native) or _tir_digest(mod) != task.tir:
        yield "native_workload"
    if record.target is None or not tvm.ir.structural_equal(record.target, ex.target):
        yield "native_target"
    expected = ms.arg_info.ArgInfo.from_prim_func(mod["main"])
    if record.payload[3] != [i.as_json() for i in expected]:
        yield "native_arguments"
    if trial.trace != tuple(inst[0] for inst in record.instructions):
        yield "native_trace"
    if trial.unit != "s" or trial.samples != tuple(record.run_secs):
        yield "native_samples"
    samples = {i for i, inst in enumerate(record.instructions) if inst[0].startswith("Sample")}
    decisions = {
        d[0]
        for d in record.trace[1]
        if isinstance(d, list) and len(d) == 2 and type(d[0]) is int and d[1] is not None
    }
    if not samples.issubset(decisions):
        yield "missing_decision"
    if len(decisions) != len(record.trace[1]) or decisions - samples:
        yield "invalid_decision"
    # Ordinary LLVM may emit Parallel even with a one-worker runtime. Only
    # independently admitted programs are eligible for this branch.
    learned = _admitted(ex, task, record) is not None
    if learned:
        from ..tuning.evolution import ordinary, trace_issue

        if (
            group is None
            or not ex.generation.config.evolutionary
            or not ordinary(ex, task)
            or ex.target.kind.name != "llvm"
            or int(ex.target.attrs.get("num-cores", 1)) != 1
            or trace_issue(record.instructions)
        ):
            yield "llvm_contract"
    panel = ex.tune_panels and task.schedule in ("panel", "identity")
    deployed = ex.tune_dense and task.schedule in ("auto_llvm", "auto_tensor", "identity")
    if deployed and trial.context != task.id:
        yield "dense_context"
    if panel and trial.context != task.id:
        yield "panel_context"
    pooled = ("im2col" in task.options and task.execution.threads > 1) or (
        panel and task.schedule == "panel"
    )
    if "Bind" in trial.trace or ("Parallel" in trial.trace and not (pooled or learned or deployed)):
        yield "nonserial_trace"
    if (bool(task.kernel) and not panel) != ("Tensorize" in trial.trace):
        yield "kernel_contract"
    if "TransformLayout" in trial.trace:
        # This stage owns the constant transformation. A second implicit layout
        # rewrite would alter that contract and can cause writes to native history.
        yield "unplanned_layout_rewrite"
    if task.schedule == "identity" and trial.trace != ("EnterPostproc",):
        yield "nontrivial_trace"


def _replay(ex, task, record):
    mod = ex.tasks[task.id].dispatched[0]
    sch = tir.Schedule(mod, seed=1, debug_mask="all")
    record.trace.apply_to_schedule(sch, remove_postproc=False)
    return sch.mod


def _resolve(ex, observations, database, baseline):
    observations = tuple(sorted(observations, key=lambda item: item.id))
    _unique((o.id for o in observations), "observation ID")
    ex.study.validate(ex.assessment)
    tasks = {t.id: t for t in ex.study.tasks}
    groups = {}
    if ex.generation is not None:
        from ..space.replay import checked_groups, expected_program

        groups = checked_groups(ex)
    elif any(t.space.startswith("flex.") for t in tasks.values()):
        raise ValueError("missing generator description")
    rows, records = _read(database, observations)
    checks = review(ex.study, [replace(o.trial, replayed=True) for o in observations])
    issues = {}
    scheduled = {}
    programs = {}
    trials = []
    for o, check in zip(observations, checks):
        record = rows.get(o.native)
        task = tasks.get(o.trial.task)
        problems = list(check.reasons)
        group = groups.get(o.trial.task)
        if task is not None:
            problems.extend(_issues(ex, task, o, record, group))
        if not problems and task.use_meta_schedule:
            try:
                expected = None
                admitted = _admitted(ex, task, record)
                if group is not None and admitted is None:
                    expected, problem = expected_program(ex, group, task, record)
                    if problem:
                        problems.append(problem)
                elif ex.tune_dense and task.schedule in ("auto_llvm", "auto_tensor"):
                    from .auto_dense import checked_dense_trace

                    expected = checked_dense_trace(ex, task, record.trace)
                elif ex.tune_panels and task.schedule == "panel":
                    from .panel_search import checked_trace

                    _, expected = checked_trace(ex, task, record.trace)
                elif (ex.tune_panels or ex.tune_dense) and task.schedule == "identity":
                    expected = ex.tasks[task.id].dispatched[0]
                elif admitted is None and not checked_binding(ex, task, record):
                    problems.append("kernel_implementation")
                if not problems:
                    if o.native not in records:
                        records[o.native] = record.replay()
                    # The native workload is the shared context representative. The
                    # compiler lowers the selected branch's own, possibly distinct TIR.
                    scheduled_mod = _replay(ex, task, records[o.native])
                    if admitted is not None and _tir_digest(scheduled_mod) != admitted:
                        problems.append("llvm_replay")
                    elif expected is not None and not tvm.ir.structural_equal(
                        scheduled_mod, expected
                    ):
                        problems.append("generator_replay")
                    elif "im2col" in task.options and not tvm.ir.structural_equal(
                        scheduled_mod, patch_schedule(ex, task).mod
                    ):
                        problems.append("im2col_schedule")
                    else:
                        scheduled_mod = lower_replayed_tile(
                            ex, task, scheduled_mod, embed_import=group is None
                        )
                        programs[o.id] = scheduled_mod
                        scheduled[o.id] = _tir_digest(scheduled_mod)
            except (tvm.error.TVMError, ValueError, TypeError, IndexError):
                problems.append("trace_replay")
        if problems:
            issues[o.id] = tuple(sorted(set(problems)))
        trials.append(replace(o.trial, replayed=not problems))
    result = _select(ex.assessment, ex.study, trials, baseline=baseline)
    return Selection(ex.source, observations, result, issues, scheduled), programs


def select(extraction, observations, *, database=None, baseline="both"):
    """Audit the original records before ranking their complete, legal alternatives.

    Pass an existing native Database, a local JSON history path or a list of
    local paths. Paths avoid loading unrelated traces on restart.
    """
    if extraction.independent:
        raise ValueError("per_call alternatives require select_graph")
    return _resolve(extraction, observations, database, baseline)[0]


def checked_programs(ex, plan, database):
    """Re-establish every selected association, including after process restart."""
    if plan.source != ex.source or plan.result.study != ex.study:
        raise ValueError("stale study, source, target or compiler mismatch")
    if plan.result.estimate.unresolved:
        raise ValueError("cannot compile an incomplete selection")
    current, programs = _resolve(ex, plan.observations, database, plan.result.baseline)
    if current != plan:
        raise ValueError("cannot reproduce saved selection from current records")
    return programs
