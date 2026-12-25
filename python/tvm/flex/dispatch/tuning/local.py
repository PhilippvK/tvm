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

"""Fresh, resumable serial FLEX measurements on the host."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import tvm
from tvm import meta_schedule as ms

from .. import compiler as fc
from ..compiler.history import _read
from ..validation.journal import atomic
from . import host, scheduler


def _control(ex, task, worker, db):
    mod = ex.tasks[task.id].dispatched[0]
    start = perf_counter_ns()
    path = worker.build(task.id, mod)
    compile_us = host.elapsed(start)
    start = perf_counter_ns()
    samples = worker.measure(task.id, path)
    effort = dict(
        correct=True, launch_ok=True, compile_us=compile_us, tuning_us=host.elapsed(start)
    )
    if not task.use_meta_schedule:
        return fc.observe(ex, task.id, run_secs=samples, **effort)
    sch = tvm.tir.Schedule(mod)
    sch.enter_postproc()
    record = ms.database.TuningRecord(
        sch.trace,
        db.commit_workload(mod),
        list(samples),
        ex.target,
        ms.arg_info.ArgInfo.from_prim_func(mod["main"]),
    )
    db.commit_tuning_record(record)
    return fc.observe(ex, task.id, record, **effort)


class _Session:
    """One explicit database and ledger. Only completed checks can become observations."""

    def __init__(self, planner, directory, worker, previous, history):
        self.planner = planner
        self.directory = directory
        self.worker = worker
        self.ledger = previous.ledger
        self.external = list(previous.external)
        self.database = ms.database.JSONDatabase(work_dir=str(directory))
        # Never open an arbitrary old JSONDatabase for eager native replay. The
        # planner verified referenced rows against the current extraction first.
        rows, _ = _read(history, previous.selection.observations)
        for row in rows.values():
            record = row.replay()
            self.database.commit_workload(record.workload.mod)
            self.database.commit_tuning_record(record)
        if self.report() != previous:
            raise ValueError("could not restore the checked native rows")
        if self.ledger.active:
            self.ledger = planner.fail(self.ledger, "interrupted")
        self.latest = None

    def report(self):
        return self.planner.report(self.ledger, database=self.database, observations=self.external)

    def controls(self):
        ex = self.planner.extraction
        known = {o.trial.task for o in self.external}
        available = {k for k in ("default", "trivial") if self.planner.plan.baseline in ("both", k)}
        required = {s.task for v in ex.study.variants if v.control in available for s in v.steps}
        for task in ex.study.tasks:
            if task.id in required and task.id not in known:
                self.external.append(_control(ex, task, self.worker, self.database))
        self.save()

    def save(self):
        self.latest = self.report()
        atomic(self.directory / "flex-summary.txt", (self.latest.render() + "\n").encode())
        atomic(self.directory / "flex-report.json", (self.latest.to_json() + "\n").encode())

    def run(self, stop_after, console):
        pending = self.planner.pending(self.ledger)[:stop_after]
        scheduler.tune(
            self.planner,
            pending,
            work_dir=self.directory,
            database=self.database,
            builder=_Builder(self),
            runner=_Runner(self),
            callback=_Join(self),
            latest=lambda: self.latest,
            console=console,
        )
        self.planner.resume(self.latest, database=self.directory)
        return self.latest


def _error(phase, err):
    kind = "timeout" if isinstance(err, TimeoutError) else "failed"
    return f"{phase}_{kind} {str(err)[-480:]}"


@ms.derived_object
class _Builder(ms.builder.PyBuilder):
    def __init__(self, session):
        self.session = session

    def build(self, build_inputs):
        (inp,) = build_inputs
        run = self.session
        run.ledger = run.planner.submit(run.ledger)
        run.save()
        candidate = run.planner.candidates[run.ledger.active.candidate]
        if not tvm.ir.structural_equal(inp.mod, candidate.mod) or not tvm.ir.structural_equal(
            inp.target, run.planner.extraction.target
        ):
            raise ValueError("scheduler submitted an unexpected module or target")
        run.start = start = perf_counter_ns()
        try:
            path = run.worker.build(candidate.task, inp.mod)
        except Exception as err:
            run.compile_us = host.elapsed(start)
            return [ms.builder.BuilderResult(None, _error("build", err))]
        run.ledger = run.planner.built(run.ledger, compile_us=host.elapsed(start))
        return [ms.builder.BuilderResult(path, None)]


@ms.derived_object
class _Runner(ms.runner.PyRunner):
    def __init__(self, session):
        self.session = session

    def run(self, runner_inputs):
        if not runner_inputs:
            return []
        (inp,) = runner_inputs
        run = self.session
        candidate = run.planner.candidates[run.ledger.active.candidate]
        start = perf_counter_ns()
        try:
            values = run.worker.measure(candidate.task, str(inp.artifact_path))
            result = ms.runner.RunnerResult(list(values), None, None)
        except Exception as err:
            result = ms.runner.RunnerResult(None, _error("run", err), None)
        run.run_us = host.elapsed(start)
        return [ms.runner.RunnerFuture(lambda: True, lambda: result)]


@ms.derived_object
class _Join(ms.measure_callback.PyMeasureCallback):
    def __init__(self, session):
        self.session = session

    def apply(self, task_scheduler, task_id, measure_candidates, builder_results, runner_results):
        run = self.session
        (build,), (result,) = builder_results, runner_results
        wall = host.elapsed(run.start)
        if build.error_msg:
            run.ledger = run.planner.fail(
                run.ledger, str(build.error_msg), compile_us=run.compile_us, wall_us=wall
            )
        elif result.error_msg:
            run.ledger = run.planner.fail(
                run.ledger, str(result.error_msg), run_us=run.run_us, wall_us=wall
            )
        else:
            observation = run.planner.observe(
                run.ledger,
                run.database,
                run_secs=tuple(map(float, result.run_secs)),
                correct=True,
                launch_ok=True,
            )
            run.ledger = run.planner.complete(
                run.ledger, observation, database=run.database, run_us=run.run_us, wall_us=wall
            )
        run.save()


def tune(
    planner,
    directory,
    *,
    options=host.Options(),
    previous=None,
    history=None,
    stop_after=None,
    console=None,
):
    """Run up to stop_after new proposals and preserve the original restart inputs."""
    if not directory or (stop_after is not None and stop_after < 0):
        raise ValueError("supply a new -o directory and a nonnegative --flex-stop-after")
    directory = Path(directory)
    if directory.exists():
        raise ValueError("FLEX live needs a new output directory")
    protocol = host.protocol(planner.extraction, options)
    protocol["plan"] = planner.plan.id
    previous = previous or planner.report()
    if previous.selection.errors:
        raise ValueError("rejected history cannot seed real measurements")
    if previous.ledger.attempts or previous.external:
        if history is None or not (Path(history) / "flex-session.json").is_file():
            raise ValueError("resume requires a measured FLEX live session")
        if json.loads((Path(history) / "flex-session.json").read_text()) != protocol:
            raise ValueError("live measurement protocol changed")
    planner.resume(previous, database=history)
    directory.mkdir(parents=True)
    atomic(
        directory / "flex-session.json",
        (json.dumps(protocol, indent=2, sort_keys=True) + "\n").encode(),
    )
    with TemporaryDirectory() as work:
        worker = host.Worker(planner.extraction, work, options)
        try:
            session = _Session(planner, directory, worker, previous, history)
            session.controls()
            return session.run(stop_after, console)
        finally:
            worker.close()
