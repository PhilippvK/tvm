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

"""FLEX CPU CLI integration with native scheduler callbacks and read-only resume."""

from dataclasses import replace

import numpy as np
import tvm
import pytest
from tvm import meta_schedule as ms
from tvm.driver import flex
from tvm.driver.flex.main import _main
from tvm.flex.dispatch import tuning
from tvm.flex.dispatch.tuning import live
from test_flex_planning import HOST, fixture


def read(directory):
    report = tuning.Report.from_json((directory / "flex-report.json").read_text())
    view = live.Snapshot.from_json((directory / "flex-live.json").read_text())
    assert view.result == report.selection.result
    assert view.progress == report.progress
    assert view.render() + "\n" == (directory / "flex-live.txt").read_text()
    assert report.render() + "\n" == (directory / "flex-summary.txt").read_text()
    assert not report.selection.errors
    return report, view


def test_native_join_resume_and_compiled_output(tmp_path, monkeypatch, capsys):
    path, model, _, space = fixture(tmp_path)
    partial, done = tmp_path / "partial", tmp_path / "done"
    first = ["tune", "--flex-live", "--target", HOST, "--number", "2", "--repeat", "3"]
    events = []
    native = ms._ffi_api.TaskSchedulerTaskStats

    def track(scheduler):
        result = native(scheduler)
        events.append(tuple((int(r["trials"]), bool(r["done"])) for r in result))
        return result

    monkeypatch.setattr(ms._ffi_api, "TaskSchedulerTaskStats", track)
    assert (
        _main(
            first
            + [
                "--trials",
                "4",
                "--flex-stop-after",
                "1",
                "--flex-space",
                str(space),
                "-o",
                str(partial),
                str(path),
            ]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    assert "FLEX | serial" in stdout and "submitted 1/4" in stdout
    assert "mmoodd" not in stdout
    a, view = read(partial)
    assert a.progress.completed == 1 and a.progress.remaining == 3
    assert sum(r.trials for r in view.scheduler) == 1
    assert any(n and not done for event in events for n, done in event)
    assert all(ended for _, ended in events[-1])
    assert all(e.total_us for e in view.result.controls.values())
    assert view.result.estimate.total_us > 0
    assert len(a.external) == 4 and len(a.selection.observations) == 5
    assert all(len(o.trial.samples) == 3 for o in a.selection.observations)
    assert a.progress.compile_us > 0 and a.progress.run_us > 0
    original = {p: p.read_bytes() for p in partial.iterdir() if p.is_file()}
    resume = ["--flex-resume", str(partial), "-o", str(done), str(path)]
    assert _main(first[:-1] + ["4"] + resume) == 4
    assert not done.exists()
    assert _main(first + resume) == 0
    b, view = read(done)
    assert b.progress.completed == 4 and b.progress.failed == 0
    assert sum(r.trials for r in view.scheduler) == 3  # new session only
    assert b.external == a.external and b.ledger.attempts[:1] == a.ledger.attempts
    assert all(p.read_bytes() == content for p, content in original.items())
    # Compare public replay, CLI replay, the exact chosen manifest and the graph.
    factory = flex.replay(model, HOST, b, database=done)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(factory.flex_manifest.to_json())
    package = tmp_path / "compiled.tar"
    assert (
        _main(
            [
                "compile",
                "--flex-replay",
                str(done),
                "--flex-manifest",
                str(manifest),
                "--target",
                HOST,
                "-o",
                str(package),
                str(path),
            ]
        )
        == 0
    )
    x = np.arange(24, dtype="int8").reshape(3, 8) - 13
    run = flex.run(flex.Package(str(package)), device="cpu", inputs={"x": x})
    weights = np.arange(32, dtype="int32").reshape(4, 8)
    for i, offset in enumerate((0, 1, 0)):
        np.testing.assert_array_equal(
            run.outputs[f"output_{i}"], x.astype("int32") @ (weights + offset).T
        )
    offline = tmp_path / "offline"
    assert (
        _main(
            [
                "tune",
                "--flex-plan-only",
                "--target",
                HOST,
                "--flex-resume",
                str(done),
                "-o",
                str(offline),
                str(path),
            ]
        )
        == 0
    )
    assert (offline / "flex-report.json").read_bytes() == (done / "flex-report.json").read_bytes()


def test_refuse_reuse_and_remote_placement(tmp_path):
    path, _, _, space = fixture(tmp_path)
    output = tmp_path / "new"
    common = ["--target", HOST, "--flex-space", str(space), "-o", str(output), str(path)]
    for extra in (["--rpc-key", "remote"], ["--flex-stop-after", "-1"], ["--repeat", "0"]):
        assert _main(["tune", "--flex-live", *extra, *common]) == 4
        assert not output.exists()
    with pytest.raises(SystemExit):
        _main(["tune", "--flex-live", "--flex-plan-only", *common])
    output.mkdir()
    prior = output / "database_workload.json"
    prior.write_text("keep")
    assert _main(["tune", "--flex-live", *common]) == 4
    assert prior.read_text() == "keep"


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_failed_build_and_run_stay_out_of_winners(tmp_path, monkeypatch, kind):
    from tvm.flex.dispatch.tuning import host, local

    _, model, config, _ = fixture(tmp_path)
    target = HOST.replace("llvm", kind)
    spec = flex.plan(model, target, budget=3, seed=12, config=config, baseline="default")
    proposals = [q.task for q in spec.plan.initial]
    assert len(set(proposals)) == 3
    normal_build, normal_run = host.Worker.build, host.Worker.measure

    def build(self, task, mod):
        if task == proposals[0]:
            raise TimeoutError("test compiler")
        return normal_build(self, task, mod)

    def measure(self, task, path):
        if task == proposals[1]:
            raise ValueError("correctness check failed")
        return normal_run(self, task, path)

    monkeypatch.setattr(host.Worker, "build", build)
    monkeypatch.setattr(host.Worker, "measure", measure)
    previous = spec.report()
    work = tmp_path / "failure"
    done = local.tune(spec, work, previous=previous)
    assert done.progress.failed == 2 and done.progress.completed == 1
    _, view = read(work)
    assert sum(s.build_errors for s in view.scheduler) == 1
    assert sum(s.run_errors for s in view.scheduler) == 1
    assert set(view.result.controls) == {"default"}
    assert "build_timeout" in view.render() and "correctness check" in view.render()
    assert len(done.selection.observations) == 3
    assert len((work / "database_tuning_record.json").read_text().splitlines()) == 1
    assert not {a.task for a in done.selection.assignments.values()}.intersection(proposals[:2])
    assert done.selection.result.estimate.total_us is not None
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="new output"):
        local.tune(spec, work)
    with pytest.raises(ValueError, match="measured"):
        local.tune(spec, other, previous=done, history=None)


def test_closed_queue_and_unsupported_host(tmp_path):
    from tvm.flex.dispatch.tuning import host, local

    _, model, config, _ = fixture(tmp_path)
    spec = flex.plan(model, HOST, budget=1, config=config, baseline="trivial")
    work = tmp_path / "controls"
    report = local.tune(spec, work, stop_after=0)
    assert report.progress.submitted == 0 and len(report.external) == 2
    assert report.selection.result.estimate.total_us is not None
    assert read(work)[1].scheduler == ()
    with pytest.raises(ValueError, match="positive"):
        host.Options(repeat=0)

    ex = replace(
        spec.extraction, target=tvm.target.Target("c -device=flex_cpu -profile=portable_crt")
    )
    with pytest.raises(ValueError, match="host|profile|triple"):
        host.protocol(ex, host.Options())
