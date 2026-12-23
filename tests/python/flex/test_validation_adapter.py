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

"""A single charged attempt uses MetaSchedule inputs, guarded outputs and fake transport."""

from dataclasses import replace
import pytest
from tvm import meta_schedule as ms
from tvm.meta_schedule.database.records import read_records
from tvm.flex.dispatch import validation as v
from validation_fixtures import study, samples


@pytest.mark.parametrize(
    "fault,reason,built",
    [
        ("build", "build_failed", False),
        ("timeout", "runner_timeout", True),
        ("launch", "launch_failed", True),
        ("transport", "runner_failed", True),
        ("cancel", "cancelled", True),
    ],
)
def test_failures_are_charged_and_cleanup_precedes_the_next_submission(
    tmp_path, fault, reason, built
):
    spec = study(protocol=v.Protocol(max_polls=2))
    path = tmp_path / "study"
    session = v.Session.create(spec, path)
    failed = session.step(replace(samples(), fault=fault))
    assert failed.status == "failed" and failed.built == built and failed.reasons == (reason,)
    assert not list(path.glob("build-*")) and not read_records(path)
    assert session.report().progress.remaining == 1
    assert session.report().selection.result.estimate.total_us is None
    outcome = session.outcomes[0]
    assert outcome.attempt == failed.id and outcome.polls <= 2
    if fault == "timeout":
        assert outcome.cancelled and outcome.polls == 2
    assert not session.planner.pending(session.ledger)
    success = session.step(samples(), repeat=failed.id)
    assert success.status == "completed"
    report = session.report()
    assert report.progress.retried == 1 and report.progress.submitted == 2
    assert report.selection.result.estimate.total_us == pytest.approx(4)
    assert len(read_records(path)) == 1
    with pytest.raises(ValueError, match="budget"):
        session.step(samples(), repeat=success.id)


def test_build_and_run_are_ordered_and_durable(tmp_path, monkeypatch):
    from tvm.flex.dispatch.validation import journal

    spec = study()
    path = tmp_path / "study"
    session = v.Session.create(spec, path)
    events = []
    original_build = ms.builder.Builder.build
    original_run = ms.runner.Runner.run

    def wrap_build(builder, inputs):
        (inp,) = inputs
        assert isinstance(inp, ms.builder.BuilderInput)
        assert journal.load(path).ledger.active.status == "submitted"
        events.append("builder")
        return original_build(builder, inputs)

    def wrap_run(runner, inputs):
        (inp,) = inputs
        assert isinstance(inp, ms.runner.RunnerInput)
        assert len(inp.args_info) == 3 and inp.device_type == "cpu"
        assert journal.load(path).ledger.active.status == "built"
        events.append("runner")
        return original_run(runner, inputs)

    monkeypatch.setattr(ms.builder.Builder, "build", wrap_build)
    monkeypatch.setattr(ms.runner.Runner, "run", wrap_run)
    assert session.step(samples()).status == "completed"
    assert events == ["builder", "runner"]


def test_incompatible_simulation_is_free_and_makes_no_native_row(tmp_path):
    session = v.Session.create(study(), tmp_path / "study")
    for times in ((2e-6,), (0.0, 1e-6), (float("inf"), 1e-6), (-1e-6, 1e-6)):
        with pytest.raises(ValueError):
            session.step(v.Simulation(times))
    assert not session.ledger.attempts
    assert session.report().progress.remaining == 2


def test_wrong_standalone_answer_is_charged_and_unusable(tmp_path):
    from compiler_fixtures import extract, one_dense
    from validation_fixtures import dense_data, SERIAL, SCALAR

    base = extract(one_dense(), target=SCALAR)
    inputs, expected, cases = dense_data(base)
    (task,) = cases
    case = cases[task]
    cases[task] = v.Case(case.inputs, (expected[0] + 1,))
    spec = v.create(base, inputs=inputs, outputs=expected, cases=cases, budget=1, config=SERIAL)
    session = v.Session.create(spec, tmp_path / "bad")
    outcome = session.step(samples())
    assert outcome.reasons == ("output_mismatch",)
    assert session.outcomes[0].check.reason == "output_mismatch"
    assert not read_records(session.folder)
    assert session.report().progress.remaining == 0


@pytest.mark.parametrize("when,reason", [("build", "build_timeout"), ("run", "runner_timeout")])
def test_worker_timeout_is_bounded_and_cancelled(tmp_path, monkeypatch, when, reason):
    from tvm.flex.dispatch.validation import adapter

    limits = v.Protocol(build_timeout_s=27, run_timeout_s=3)
    session = v.Session.create(study(protocol=limits), tmp_path / "study")

    def timeout(worker, func, args, timeout):
        if func == adapter._build:
            assert timeout == 27
            if when != "build":
                return None
        else:
            assert timeout == 3
        raise TimeoutError

    monkeypatch.setattr(adapter, "_worker_call", timeout)
    item = session.step(samples())
    assert item.reasons == (reason,) and session.outcomes[-1].cancelled
    assert not list(session.folder.glob("build-*"))


def test_damaged_immutable_study_cannot_publish_new_evidence(tmp_path):

    spec = study()
    session = v.Session.create(spec, tmp_path / "damaged")
    task = next(iter(spec.cases))
    # A caller holding an ndarray can reshape it despite immutable backing bytes.
    spec.cases[task].inputs[0].shape = (1, 24)
    with pytest.raises(ValueError, match="case|input|shape|contract"):
        session.step(samples())
    assert not session.ledger.attempts
