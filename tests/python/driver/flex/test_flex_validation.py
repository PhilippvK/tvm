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

"""An explicitly synthetic, opt-in CLI session never invokes live tuning."""

from dataclasses import replace
import json

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.driver.flex.main import _main
from tvm.flex.dispatch import validation as v, space, tuning
from test_flex_planning import forbid_measurement, HOST


def example(root, *, fault=None):
    from tvm.driver.flex import validation as command
    from tvm.driver.flex.planning import _extract, PlanInputs
    from tvm.driver.tvmc.frontends import load_model

    path = root / "model.relay"
    x = relay.var("x", shape=(3, 8), dtype="int8")
    a = np.arange(24, dtype="int8").reshape(3, 8) - 13
    w = np.arange(32, dtype="int8").reshape(4, 8)
    y = a.astype("int32") @ w.astype("int32").T
    mod = tvm.IRModule.from_expr(relay.nn.dense(x, relay.const(w), out_dtype="int32"))
    path.write_text(mod.astext(show_meta_data=True))
    model = load_model(str(path), generate_missing_params=False)
    target = HOST.replace("portable_multi_dotp,portable_dotp", "portable_dotp")
    base = _extract(model, target, PlanInputs())
    args = {"x": a}
    # Scalar and the single-lane pack have different physical shapes.
    from tvm.flex.intrin.packing import pack_weight

    cases = {}
    for task in base.study.tasks:
        if task.id in base.search_tasks:
            weight = (
                pack_weight(w, base.assessment.resolution.profile.catalog.get(task.kernel.id))
                if task.packing
                else w
            )
            cases[task.id] = v.Case((a, weight), (y,))
    config = space.Config(rules=("serial",), orders=("mn",))
    spec = v.create(base, inputs=args, outputs=(y,), cases=cases, budget=2, config=config)
    recipe = command.Recipe(
        plan=spec.planner.plan.id,
        config=config,
        simulations=tuple(v.Simulation((k * 1e-6,) * 2, fault=fault) for k in (3, 1)),
    )
    vectors = root / "vectors.npz"
    command.write_vectors(vectors, inputs=args, outputs=(y,), cases=cases)
    with pytest.raises(FileExistsError):
        command.write_vectors(vectors, inputs=args, outputs=(y,), cases=cases)
    (root / "recipe.json").write_text(recipe.to_json())
    return [
        "validate",
        str(path),
        "--target",
        target,
        "--recipe",
        str(root / "recipe.json"),
        "--vectors",
        str(vectors),
    ], recipe


def test_validate_help(capsys):
    with pytest.raises(SystemExit) as exc:
        _main(["validate", "--help"])
    assert exc.value.code == 0
    assert "synthetic" in capsys.readouterr().out


def test_partial_resume_verify_and_compile(tmp_path, monkeypatch, capsys):
    forbid_measurement(monkeypatch)
    args, recipe = example(tmp_path)
    folder = tmp_path / "session"
    assert _main(args + ["-o", str(folder), "--steps", "1"]) == 0
    assert "synthetic" in capsys.readouterr().out
    assert not (folder / "verification.json").exists()
    assert _main(args + ["--verify", str(folder)]) == 4
    before = (folder / "checkpoint.json").read_bytes()
    path = tmp_path / "recipe.json"
    path.write_text(replace(recipe, simulations=recipe.simulations[::-1]).to_json())
    assert _main(args + ["--resume", str(folder)]) == 4
    assert before == (folder / "checkpoint.json").read_bytes()
    # Even simultaneous edits to both copies must not relabel paid results.
    saved = folder / "recipe.json"
    old = saved.read_bytes()
    saved.write_text(path.read_text() + "\n")
    assert _main(args + ["--resume", str(folder)]) == 4
    assert before == (folder / "checkpoint.json").read_bytes()
    saved.write_bytes(old)
    path.write_text(recipe.to_json())
    assert _main(args + ["--resume", str(folder)]) == 0
    report = tuning.Report.from_json((folder / "flex-report.json").read_text())
    assert report.progress.submitted == 2 and report.progress.remaining == 0
    assert report.selection.result.estimate.total_us == pytest.approx(1)
    files = {f: f.read_bytes() for f in folder.iterdir()}
    assert _main(args + ["--verify", str(folder)]) == 0
    assert _main(args + ["-o", str(folder)]) == 4
    assert files == {f: f.read_bytes() for f in folder.iterdir()}
    dest = tmp_path / "graph.tar"
    assert (
        _main(
            [
                "compile",
                args[1],
                "--target",
                args[3],
                "--flex-history",
                str(folder),
                "--flex-replay",
                str(folder / "flex-report.json"),
                "--flex-inputs",
                str(folder / "flex-inputs.json"),
                "--flex-manifest",
                str(folder / "flex-manifest.json"),
                "-o",
                str(dest),
            ]
        )
        == 0
    )
    assert dest.is_file()
    (folder / "flex-manifest.json").write_text("{}")
    assert _main(args + ["--verify", str(folder)]) == 4
    assert (folder / "flex-manifest.json").read_text() == "{}"


def test_rejected_vectors_plan_and_mode_consume_nothing(tmp_path, monkeypatch):
    forbid_measurement(monkeypatch)
    args, recipe = example(tmp_path)
    folder = tmp_path / "session"
    path = tmp_path / "recipe.json"
    path.write_text(replace(recipe, plan="wrong").to_json())
    assert _main(args + ["-o", str(folder)]) == 4
    path.write_text(recipe.to_json())
    assert _main(args + ["--mlf", str(tmp_path / "out.tar"), "-o", str(folder)]) == 4
    assert _main(["--config", "other.json", *args, "-o", str(folder)]) == 4
    assert _main(args + ["-o", str(folder), "--steps", "0"]) == 4
    p = tmp_path / "vectors.npz"
    with np.load(p, allow_pickle=False) as data:
        arrays = dict(data)
    np.savez(p, **arrays, extra=np.array([object()]))
    assert _main(args + ["-o", str(folder)]) == 4
    np.savez(p, extra=np.array([object()]))
    assert _main(args + ["-o", str(folder)]) == 4
    assert not folder.exists()


def test_no_coverage_after_simulated_launch_failure(tmp_path, monkeypatch):
    forbid_measurement(monkeypatch)
    args, _ = example(tmp_path, fault="launch")
    folder = tmp_path / "session"
    assert _main(args + ["-o", str(folder)]) == 4
    assert not (folder / "verification.json").exists()
    state = json.loads((folder / "checkpoint.json").read_text())
    assert [o["reason"] for o in state["outcomes"]] == ["launch_failed"] * 2
    assert (folder / "database_tuning_record.json").read_bytes() == b""
    assert (folder / "flex-report.json").is_file()
