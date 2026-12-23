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

"""A MetaSchedule build and one guarded invocation. No timing evaluator or device RPC."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tvm
from tvm import meta_schedule as ms, tir
from tvm.contrib.popen_pool import PopenWorker
from tvm.meta_schedule.utils import derived_object

from ..compiler.extraction import _tir_digest
from ..features.sites import analyze
from .journal import Outcome
from .protocol import check


def _build(mod, target, config, protocol, imports, path):
    with tvm.transform.PassContext(opt_level=0, config=config):
        lib = tvm.build(mod, target=target)
    if target.kind.name == "c":
        source = lib.get_source()
        if any(source.count(k.symbol + "(") < 2 for k in imports):
            raise ValueError("missing standalone C import or call")
    lib.export_library(path, cc="gcc", options=list(protocol.flags))


def _invoke(path, case, protocol):
    module = tvm.runtime.load_module(path)
    # The C exporter and LLVM share the explicit global symbol on the candidate.
    function = module["main"]

    def run(*arrays):
        function(*(tvm.nd.from_dlpack(x) for x in arrays))

    return check(case, run, protocol=protocol)


def _worker_call(worker, func, args, timeout):
    worker.send(func, args=args, timeout=timeout)
    return worker.recv()


def imports(study, candidate):
    if _tir_digest(candidate.mod) != candidate.digest:
        raise ValueError("standalone candidate TIR changed")
    task = next(t for t in study.planner.extraction.study.tasks if t.id == candidate.task)
    analysis, _ = analyze(
        tir.Schedule(candidate.mod), study.base.assessment.resolution, trace=candidate.trace
    )
    expected = () if not task.kernel else (task.kernel.id,)
    if analysis.planned or tuple(s.kernel for s in analysis.sites) != expected:
        raise ValueError("standalone calls disagree with candidate")
    by_id = {k.id: k for k in study.contract.kernels}
    matched = tuple(by_id[s.kernel] for s in analysis.sites)
    if any(k.integrity != s.integrity for k, s in zip(matched, analysis.sites)):
        raise ValueError("standalone artifact changed")
    return matched


@derived_object
class _Builder(ms.builder.PyBuilder):
    def __init__(self, worker, study, outcome, simulation, path):
        self.worker = worker
        self.study = study
        self.outcome = outcome
        self.simulation = simulation
        self.path = path

    def build(self, build_inputs):
        (inp,) = build_inputs
        if self.simulation.fault == "build":
            return [ms.builder.BuilderResult(None, "simulated build failure")]
        protocol = self.study.contract.protocol
        args = (
            inp.mod,
            inp.target,
            dict(self.study.base.config),
            protocol,
            self.outcome.imports,
            self.path,
        )
        try:
            _worker_call(self.worker, _build, args, protocol.build_timeout_s)
        except TimeoutError:
            return [ms.builder.BuilderResult(None, "build_timeout")]
        except Exception as err:
            return [ms.builder.BuilderResult(None, str(err) or type(err).__name__)]
        return [ms.builder.BuilderResult(self.path, None)]


@derived_object
class _Runner(ms.runner.PyRunner):
    def __init__(self, worker, protocol, case, simulation):
        self.worker = worker
        self.protocol = protocol
        self.case = case
        self.simulation = simulation
        self.checked = None

    def run(self, runner_inputs):
        (inp,) = runner_inputs
        fault = self.simulation.fault
        if fault in ("timeout", "cancel"):
            return [ms.runner.RunnerFuture(lambda: False, lambda: None)]
        error = None
        if fault == "launch":
            error = "launch_failed"
        elif fault == "transport":
            error = "runner_failed"
        else:
            try:
                self.checked = _worker_call(
                    self.worker,
                    _invoke,
                    (str(inp.artifact_path), self.case, self.protocol),
                    self.protocol.run_timeout_s,
                )
                error = self.checked.reason
            except TimeoutError:
                error = "runner_timeout"
            except Exception as err:
                error = str(err) or type(err).__name__
        samples = None if error else list(self.simulation.samples)
        result = ms.runner.RunnerResult(samples, error, None)
        return [ms.runner.RunnerFuture(lambda: True, lambda: result)]


def _run(worker, study, candidate, sim, path, outcome):
    protocol = study.contract.protocol
    runner = _Runner(worker, protocol, study.cases[candidate.task], sim)
    args = ms.arg_info.ArgInfo.from_prim_func(candidate.mod["main"])
    (future,) = runner.run([ms.runner.RunnerInput(path, "cpu", args)])
    if sim.fault == "cancel":
        return replace(outcome, reason="cancelled", cancelled=True)
    for count in range(1, protocol.max_polls + 1):
        if future.done():
            result = future.result()
            proof = runner.checked
            outcome = replace(outcome, polls=count, check=proof)
            if result.error_msg:
                detail = str(result.error_msg)
                if proof and not proof.ok:
                    return replace(outcome, reason=proof.reason)
                reason = (
                    detail if detail in ("launch_failed", "runner_timeout") else "runner_failed"
                )
                return replace(
                    outcome,
                    reason=reason,
                    detail=detail[-1024:],
                    cancelled=reason == "runner_timeout",
                )
            if not proof or not proof.ok or tuple(map(float, result.run_secs or ())) != sim.samples:
                return replace(outcome, reason="invalid_result")
            return replace(outcome, reason=None)
    return replace(outcome, reason="runner_timeout", polls=protocol.max_polls, cancelled=True)


def execute(folder, study, active, simulation, built):
    """Run the charged candidate. The owner persists a successful build before launch."""
    candidate = study.planner.candidates[active.candidate]
    proof = Outcome(active.id, reason="build_failed")
    try:
        matched = imports(study, candidate)
    except (ValueError, tvm.error.TVMError) as err:
        return replace(proof, reason="candidate_mismatch", detail=str(err)[-1024:])
    proof = replace(proof, imports=matched)
    with TemporaryDirectory(dir=folder, prefix="build-") as work:
        worker = PopenWorker()
        try:
            path = str(Path(work) / "candidate.so")
            builder = _Builder(worker, study, proof, simulation, path)
            (result,) = builder.build([ms.builder.BuilderInput(candidate.mod, study.base.target)])
            if result.error_msg or not result.artifact_path:
                detail = str(result.error_msg)
                reason = "build_timeout" if detail == "build_timeout" else "build_failed"
                return replace(
                    proof, reason=reason, detail=detail[-1024:], cancelled=reason == "build_timeout"
                )
            built()
            return _run(
                worker,
                study,
                candidate,
                simulation,
                str(result.artifact_path),
                replace(proof, reason="runner_failed"),
            )
        finally:
            # One subprocess per charged attempt, including cancellation or an exception.
            worker.kill()
