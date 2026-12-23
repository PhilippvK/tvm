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

from dataclasses import dataclass, replace
from typing import Mapping, Optional, Tuple

import tvm
from tvm import meta_schedule as ms, tir

from ..model import VERSION, Trial, _Document, _digest, _unique
from ..records import review
from ..result import Result
from ..selection import select as _select
from .extraction import _tir_digest


@dataclass(frozen=True)
class Observation(_Document):
    """The native reference is content-addressed. Only a fixed control may omit it."""

    trial: Trial
    native: Optional[str]
    version: int = VERSION

    @property
    def id(self):
        return self.trial.id


@dataclass(frozen=True)
class Selection(_Document):
    """Portable evidence and assignments. The caller retains its own native database."""

    observations: Tuple[Observation, ...]
    result: Result
    errors: Mapping[str, Tuple[str, ...]]
    scheduled: Mapping[str, str]
    version: int = VERSION


def _reference(record):
    return _digest("native", (_tir_digest(record.workload.mod), record.as_json()))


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
):
    """Bind external correctness evidence to a native record or the fixed TOPI baseline.

    This operation neither measures nor accepts the record. Selection replays the
    native trace and independently compares its task, argument and target evidence.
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
    if trial_id is None:
        trial_id = "obs." + _digest("observation", (task_id, ref, samples))[:24]
    trial = Trial(
        id=trial_id,
        task=task_id,
        task_digest=task.digest,
        snapshot=extraction.study.snapshot,
        context=context if context is not None else task_id,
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
    return Observation(trial, ref)


def _read(database, observations):
    needed = {o.native for o in observations if o.native is not None}
    records = {}
    if database is not None and needed:
        # The default native query would truncate to top-1 before target filtering.
        for record in database.get_all_tuning_records():
            ref = _reference(record)
            if ref in needed:
                records[ref] = record
    return records


def _issues(ex, task, observation, record):
    trial = observation.trial
    if not task.use_meta_schedule:
        if observation.native or trial.trace != ("FixedTOPI",):
            yield "unexpected_history"
        return
    if record is None:
        yield "missing_native_record"
        return
    mod = ex.tasks[task.id].dispatched[0]
    if not tvm.ir.structural_equal(record.workload.mod, mod) or _tir_digest(mod) != task.tir:
        yield "native_workload"
    if record.target is None or not tvm.ir.structural_equal(record.target, ex.target):
        yield "native_target"
    expected = ms.arg_info.ArgInfo.from_prim_func(mod["main"])
    if record.args_info is None or [i.as_json() for i in record.args_info] != [
        i.as_json() for i in expected
    ]:
        yield "native_arguments"
    if trial.trace != _labels(record):
        yield "native_trace"
    if trial.unit != "s" or trial.samples != _samples(record):
        yield "native_samples"
    if any(label in ("Parallel", "Bind") for label in trial.trace):
        yield "nonserial_trace"
    if bool(task.kernel) != ("Tensorize" in trial.trace):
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
    records = _read(database, observations)
    checks = review(ex.study, [replace(o.trial, replayed=True) for o in observations])
    issues = {}
    scheduled = {}
    trials = []
    for o, check in zip(observations, checks):
        record = records.get(o.native)
        task = tasks.get(o.trial.task)
        problems = list(check.reasons)
        if task is not None:
            problems.extend(_issues(ex, task, o, record))
        if not problems and task.use_meta_schedule:
            try:
                scheduled[o.id] = _tir_digest(_replay(ex, task, record))
            except (tvm.error.TVMError, ValueError, IndexError):
                problems.append("trace_replay")
        if problems:
            issues[o.id] = tuple(sorted(set(problems)))
        trials.append(replace(o.trial, replayed=not problems))
    result = _select(ex.assessment, ex.study, trials, baseline=baseline)
    return Selection(observations, result, issues, scheduled), records


def select(extraction, observations, *, database=None, baseline="both"):
    """Audit the original records before ranking their complete, legal alternatives."""
    return _resolve(extraction, observations, database, baseline)[0]


def checked_records(ex, plan, database):
    """Re-establish every selected association, including after process restart."""
    if plan.result.study != ex.study:
        raise ValueError("stale study, source, target or compiler mismatch")
    if plan.result.estimate.unresolved:
        raise ValueError("cannot compile an incomplete selection")
    current, records = _resolve(ex, plan.observations, database, plan.result.baseline)
    if current != plan:
        raise ValueError("cannot reproduce saved selection from current records")
    return {o.id: records[o.native] for o in plan.observations if o.id in current.scheduled}
