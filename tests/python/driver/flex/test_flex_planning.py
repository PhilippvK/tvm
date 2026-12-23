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

"""The offline planner and replay paths are opt-in FLEX commands."""

import json

import pytest
from tvm.driver import flex
from tvm.driver.flex.main import _main
from tvm.driver.tvmc import autotuner


@pytest.mark.parametrize(
    "command,flag",
    [
        (["tune"], "--flex-plan-only"),
        (["micro", "tune"], "--flex-plan-only"),
        (["compile"], "--flex-replay"),
    ],
)
def test_opt_in_help(command, flag, capsys):
    with pytest.raises(SystemExit) as exc:
        _main([*command, "--help"])
    assert exc.value.code == 0
    assert flag in capsys.readouterr().out


HOST = "llvm -device=flex_cpu -profile=host_scalar -intrinsics=portable_multi_dotp,portable_dotp"
CRT = "c -device=flex_cpu -profile=portable_crt -intrinsics=portable_multi_dotp"


def fixture(tmp_path):
    import numpy as np
    import tvm
    from tvm import relay
    from tvm.driver.tvmc.frontends import load_model
    from tvm.flex.dispatch import space

    x = relay.var("x", shape=(3, 8), dtype="int8")
    a = np.arange(32, dtype="int8").reshape(4, 8)
    pairs = [relay.nn.dense(x, relay.const(a + offset), out_dtype="int32") for offset in (0, 1)]
    mod = tvm.IRModule.from_expr(relay.Tuple(pairs + [pairs[0]]))
    path = tmp_path / "model.relay"
    path.write_text(mod.astext(show_meta_data=True))
    config = space.Config(rules=("serial",), orders=("mn",))
    options = tmp_path / "space.json"
    options.write_text(config.to_json())
    return path, load_model(str(path), generate_missing_params=False), config, options


def forbid_measurement(monkeypatch):
    from tvm.driver.tvmc import micro
    from tvm import meta_schedule as ms

    def forbidden(*args, **kwargs):
        pytest.fail("offline workflow started tuning or requested a project")

    monkeypatch.setattr(autotuner, "tune_model", forbidden)
    monkeypatch.setattr(autotuner, "schedule_tasks_ms", forbidden)
    monkeypatch.setattr(micro, "tune_model", forbidden)
    monkeypatch.setattr(micro.project.TemplateProject, "from_directory", forbidden)
    monkeypatch.setattr(ms, "tune_tasks", forbidden)


@pytest.mark.parametrize("micro", [False, True])
def test_host_and_micro_use_same_python_planner(tmp_path, monkeypatch, capsys, micro):
    from tvm.flex.dispatch import tuning
    from tvm.relay.backend import Runtime, Executor

    forbid_measurement(monkeypatch)
    path, model, config, options = fixture(tmp_path)
    target = CRT if micro else HOST
    folder = tmp_path / "out"
    command = ["micro", "tune"] if micro else ["tune"]
    args = command + [
        "--flex-plan-only",
        "--trials",
        "2",
        "--target",
        target,
        "--flex-seed",
        "19",
        "--baseline",
        "trivial",
        "--flex-space",
        str(options),
        "-o",
        str(folder),
        str(path),
    ]
    assert _main(args) == 0
    text = capsys.readouterr().out
    report = tuning.Report.from_json((folder / "flex-report.json").read_text())
    kw = (
        dict(runtime=Runtime("crt", {"system-lib": True}), executor=Executor("aot"))
        if micro
        else {}
    )
    expected = flex.plan(model, target, budget=2, seed=19, baseline="trivial", config=config, **kw)
    assert report == expected.report()
    assert report.progress.planned == 2 and report.progress.submitted == 0
    assert report.render() in text
    assert (folder / "flex-summary.txt").read_text() == report.render() + "\n"
    assert not list(folder.glob("database*.json"))


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_restart_cli_then_replay_complete_plan(tmp_path, monkeypatch, kind):
    import numpy as np
    from tvm import meta_schedule as ms
    from tvm.flex.dispatch import tuning

    forbid_measurement(monkeypatch)
    path, model, config, options = fixture(tmp_path)
    target = HOST.replace("llvm", kind)
    spec = flex.plan(model, target, budget=6, seed=11, config=config)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    ledger = spec.start()
    prices = {"call0.i8_multi4": 2, "call1.i8_dot4": 3}
    variants = {link.task: link.variant for link in spec.extraction.links}
    for p in spec.plan.initial:
        ledger = spec.built(spec.submit(ledger), compile_us=2)
        obs = spec.observe(
            ledger,
            db,
            run_secs=[prices.get(variants[p.task], 8) * 1e-6],
            correct=True,
            launch_ok=True,
            timestamp=1.0,
        )
        ledger = spec.complete(ledger, obs, database=db, run_us=9, wall_us=15)
    report = spec.report(ledger, database=db)
    assert report.selection.result.estimate.total_us == pytest.approx(5)
    saved = tmp_path / "flex-report.json"
    saved.write_text(report.to_json())
    manifest = flex.replay(model, target, report, database=tmp_path).flex_manifest
    archive = tmp_path / "expected.json"
    archive.write_text(manifest.to_json())
    files = {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    args = ["--target", target, "--flex-history", str(tmp_path)]
    output = tmp_path / "resume"
    assert (
        _main(
            [
                "tune",
                "--flex-plan-only",
                "--flex-resume",
                str(saved),
                "-o",
                str(output),
                *args,
                str(path),
            ]
        )
        == 0
    )
    again = tuning.Report.from_json((output / "flex-report.json").read_text())
    assert again == report
    package = tmp_path / "compiled.tar"
    assert (
        _main(
            [
                "compile",
                "--flex-replay",
                str(saved),
                "--flex-manifest",
                str(archive),
                *args,
                "-o",
                str(package),
                str(path),
            ]
        )
        == 0
    )
    data = np.arange(24, dtype="int8").reshape(3, 8) - 13
    run = flex.run(flex.Package(str(package)), device="cpu", inputs={"x": data})
    weights = np.arange(32, dtype="int32").reshape(4, 8)
    for i, offset in enumerate((0, 1, 0)):
        np.testing.assert_array_equal(
            run.outputs[f"output_{i}"], data.astype("int32") @ (weights + offset).T
        )
    assert files == {p: p.read_bytes() for p in tmp_path.glob("*.json")}


def test_missing_flag_invalid_schema_and_incomplete_selection_fail_before_tuning(
    tmp_path, monkeypatch, capsys
):
    forbid_measurement(monkeypatch)
    path, _, _, options = fixture(tmp_path)
    common = ["--target", HOST, str(path)]
    assert _main(["tune", "--baseline", "default", *common]) == 4
    options.write_text('{"version":123}')
    assert _main(["tune", "--flex-plan-only", "--flex-space", str(options), *common]) == 4
    assert "version" in capsys.readouterr().err
    out = tmp_path / "run"
    assert _main(["tune", "--flex-plan-only", "--trials", "0", "-o", str(out), *common]) == 0
    f = out / "flex-report.json"
    initial = f.read_bytes()
    assert _main(["tune", "--flex-plan-only", "-o", str(out), *common]) == 4
    assert f.read_bytes() == initial
    package = tmp_path / "incomplete.tar"
    assert _main(["compile", "--flex-replay", str(f), "-o", str(package), *common]) == 4
    assert "incomplete" in capsys.readouterr().err
    assert not package.exists()


def test_micro_checkpoint_to_mlf(tmp_path, monkeypatch, capsys):
    import tarfile
    from tvm import meta_schedule as ms
    from tvm.relay.backend import Runtime, Executor
    from tvm.flex.dispatch import tuning

    forbid_measurement(monkeypatch)
    path, model, config, _ = fixture(tmp_path)
    inputs = flex.PlanInputs(toolchain="test-only", numerical="integer-matrix-product")
    file = tmp_path / "inputs.json"
    file.write_text(inputs.to_json())
    spec = flex.plan(
        model,
        CRT,
        budget=4,
        config=config,
        inputs=inputs,
        runtime=Runtime("crt", {"system-lib": True}),
        executor=Executor("aot"),
    )
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    ledger = spec.start()
    partial = tmp_path / "partial.json"
    for i, _ in enumerate(spec.plan.initial):
        ledger = spec.built(spec.submit(ledger), compile_us=10)
        if i == 0:
            partial.write_text(spec.report(ledger).to_json())
        observation = spec.observe(
            ledger, db, run_secs=[1e-5], correct=True, launch_ok=True, timestamp=1.0
        )
        ledger = spec.complete(ledger, observation, database=db, run_us=6)
    record = tmp_path / "ledger.json"
    ledger.save(record)
    before = {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    out = tmp_path / "resumed"
    options = [
        "--target",
        CRT,
        "--flex-inputs",
        str(file),
        "--flex-history",
        str(tmp_path),
        str(path),
    ]
    args = [
        "micro",
        "tune",
        "--flex-plan-only",
        "--flex-resume",
        str(partial),
        "--flex-ledger",
        str(record),
        "-o",
        str(out),
    ]
    assert _main([*args, "--trials-single", "0", *options]) == 4
    assert "trials-single" in capsys.readouterr().err
    assert _main([*args, "--flex-seed", "22", *options]) == 4
    assert "stale" in capsys.readouterr().err
    assert _main([*args, *options]) == 0
    restored = tuning.Report.from_json((out / "flex-report.json").read_text())
    assert restored == spec.report(ledger, database=db)
    mlf = tmp_path / "model.tar"
    assert (
        _main(
            [
                "compile",
                "--flex-replay",
                str(out),
                "--runtime",
                "crt",
                "--runtime-crt-system-lib",
                "1",
                "--executor",
                "aot",
                "-f",
                "mlf",
                "-o",
                str(mlf),
                *options,
            ]
        )
        == 0
    )
    with tarfile.open(mlf) as package:
        info = next(m for m in package.getmembers() if m.name.endswith("metadata.json"))
        assert "modules" in json.load(package.extractfile(info))
    assert before == {p: p.read_bytes() for p in tmp_path.glob("*.json")}


def test_history_is_evidence_without_billing_previous_attempts(tmp_path, monkeypatch):
    from tvm import meta_schedule as ms
    from tvm.flex.dispatch import tuning

    forbid_measurement(monkeypatch)
    path, model, config, options = fixture(tmp_path)
    planner = flex.plan(model, HOST, budget=1, config=config)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    ledger = planner.built(planner.submit(planner.start()), compile_us=1)
    item = planner.observe(
        ledger, db, run_secs=[0.000002], correct=True, launch_ok=True, timestamp=1.0
    )
    ledger = planner.complete(ledger, item, database=db, run_us=4)
    previous = planner.report(ledger, database=db)
    (tmp_path / "selection.json").write_text(previous.selection.to_json())
    files = {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    out = tmp_path / "imported"
    assert (
        _main(
            [
                "tune",
                "--flex-plan-only",
                "--target",
                HOST,
                "--trials",
                "2",
                "--flex-space",
                str(options),
                "--flex-history",
                str(tmp_path),
                "-o",
                str(out),
                str(path),
            ]
        )
        == 0
    )
    report = tuning.Report.from_json((out / "flex-report.json").read_text())
    assert report.external == (item,)
    assert report.progress.submitted == 0 and len(report.pending) == 2
    assert report.selection == previous.selection
    assert files == {p: p.read_bytes() for p in tmp_path.glob("*.json")}


def test_opt_in_feature_audit_covers_full_queue_without_spending_budget(
    tmp_path, monkeypatch, capsys
):
    from tvm.flex.dispatch import features, tuning

    forbid_measurement(monkeypatch)
    path, model, config, options = fixture(tmp_path)
    planner = flex.plan(model, HOST, budget=0, config=config)
    expected = features.audit_study(planner)
    assert sum(len(c.proposals) for c in expected.contexts) == len(planner.plan.candidates) > 0
    args = ["tune", "--target", HOST, "--trials", "0", "--flex-space", str(options), str(path)]
    assert _main([*args, "--flex-features", "kernel"]) == 4
    out = tmp_path / "study"
    assert _main([*args, "--flex-plan-only", "--flex-features", "all", "-o", str(out)]) == 0
    saved = features.StudyAudit.from_json((out / "flex-features.json").read_text())
    assert expected == saved and saved.render() in capsys.readouterr().out
    assert planner.report() == tuning.Report.from_json((out / "flex-report.json").read_text())

    def forbidden(*args, **kwargs):
        pytest.fail("unrequested extraction")

    monkeypatch.setattr(features, "audit_study", forbidden)
    assert _main([*args, "--flex-plan-only"]) == 0
