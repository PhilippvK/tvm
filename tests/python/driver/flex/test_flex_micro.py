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
"""FLEX project parsing and runner metadata, with all board interactions mocked."""

import sys
from unittest.mock import Mock

import pytest

from tvm.driver.flex.main import main
from tvm.driver.tvmc import micro, runner


pytestmark = pytest.mark.skipif(not micro.SUPPORT_MICRO, reason="microTVM unavailable")


@pytest.fixture
def project_api(tmp_path, monkeypatch):
    # Every invocation must discover just its own project's options.
    monkeypatch.setattr(sys, "argv", ["unrelated", "micro", "build", "bogus"])
    template = Mock()
    generated = Mock()
    info = {
        "model_library_format_path": str(tmp_path / "model.tar"),
        "project_options": [
            {
                "name": "board",
                "type": "str",
                "help": "Board identifier",
                "choices": ["m4", "m7"],
                "default": None,
                "required": ["generate_project"],
                "optional": ["build", "flash", "open_transport"],
            }
        ],
    }
    template.info.return_value = info
    generated.info.return_value = info
    monkeypatch.setattr(
        micro.project.TemplateProject, "from_directory", Mock(return_value=template)
    )
    monkeypatch.setattr(
        micro.project.GeneratedProject, "from_directory", Mock(return_value=generated)
    )
    monkeypatch.setattr(micro.project, "generate_project_from_mlf", Mock())
    (tmp_path / "model.tar").touch()
    return generated


@pytest.mark.parametrize("create", ["create", "create-project"])
def test_micro_create(create, tmp_path, project_api, capsys):
    work = str(tmp_path / "work")
    archive = str(tmp_path / "model.tar")
    args = ["micro", create, work, archive, "template", "--template-dir", str(tmp_path)]
    generate = micro.project.generate_project_from_mlf
    assert main(args) == 2
    assert "--project-option" in capsys.readouterr().err
    assert main([*args, "--project-option", "board=m0"]) == 4
    assert "m0" in capsys.readouterr().err
    generate.assert_not_called()
    assert main([*args, "--project-option", "board=m4"]) == 0
    generate.assert_called_once_with(str(tmp_path), work, archive, {"board": "m4"})


def test_build_and_flash(tmp_path, project_api):
    options = ["template", "--template-dir", str(tmp_path), "--project-option", "board=m7"]
    assert main(["micro", "build", str(tmp_path), *options]) == 0
    project_api.build.assert_called_once_with()
    (tmp_path / "build").mkdir()
    assert main(["micro", "flash", str(tmp_path), *options]) == 0
    project_api.flash.assert_called_once_with()
    assert micro.project.GeneratedProject.from_directory.call_args.kwargs["options"] == {
        "board": "m7"
    }


def test_micro_run(tmp_path, project_api, monkeypatch, capsys):
    package, execute = Mock(), Mock()
    monkeypatch.setattr(runner, "TVMCPackage", package)
    monkeypatch.setattr(runner, "run_module", execute)
    args = ["micro", "run", str(tmp_path)]
    assert main([*args, "--list-options"]) == 0
    assert "board" in capsys.readouterr().out
    assert main([*args, "--project-option", "unknown=m4"]) == 4
    execute.assert_not_called()
    assert main([*args, "--project-option", "board=m4"]) == 0
    package.assert_called_once_with(package_path=tmp_path / "model.tar", project_dir=tmp_path)
    assert execute.call_args.args[1] == "micro"
    assert execute.call_args.kwargs["options"] == {"board": "m4"}
    assert main(["run", "--device", "micro", str(tmp_path)]) == 0
    assert execute.call_count == 2


def _dense():
    import numpy as np
    import tvm
    from tvm import relay
    from tvm.driver import tvmc

    x = relay.var("x", shape=(2, 8), dtype="float32")
    w = relay.const(np.arange(32, dtype="float32").reshape(4, 8))
    return tvmc.TVMCModel(tvm.IRModule.from_expr(relay.Function([x], relay.nn.dense(x, w))), {})


def _micro_args(tmp_path, target):
    return [
        "micro",
        "tune",
        "--target",
        target,
        "--trials",
        "7",
        "--trials-single",
        "3",
        "--opt-level",
        "2",
        "--disabled-pass",
        "FoldConstant",
        "--tflite-double-rounding",
        "--disable-legalize-ops",
        "qnn.dense",
        "--pass-config",
        "tir.disable_assert=1",
        "--metascheduler-module-equality",
        "ignore-ndarray",
        "-o",
        str(tmp_path / "records"),
        str(tmp_path / "model.tar"),
        "template",
        "--template-dir",
        str(tmp_path),
        "--project-option",
        "board=m4",
    ]


@pytest.mark.parametrize("driver", ["flex", "tvmc"])
@pytest.mark.parametrize("target", ["c", "llvm"])
def test_micro_tune(driver, target, project_api, tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from tvm import meta_schedule as ms
    from tvm.contrib.micro.meta_schedule import local_builder_micro, project_runner
    from tvm.driver.tvmc import autotuner, main as original

    args = _micro_args(tmp_path, target)
    monkeypatch.setattr(micro.frontends, "load_model", Mock(return_value=_dense()))
    unexpected = Mock(side_effect=AssertionError("unexpected tuner or host component"))
    monkeypatch.setattr(micro, "tune_model", unexpected)
    monkeypatch.setattr(ms.runner, "LocalRunner", unexpected)
    monkeypatch.setattr(ms.builder, "LocalBuilder", unexpected)
    monkeypatch.setattr(ms.tune, "tune_tasks", unexpected)
    extract = Mock(return_value=[object()])
    builder, runner_factory = Mock(), Mock()
    monkeypatch.setattr(ms.relay_integration, "extract_tasks", extract)
    monkeypatch.setattr(local_builder_micro, "get_local_builder_micro", builder)
    monkeypatch.setattr(project_runner, "ProjectRunner", runner_factory)

    def fake_search(tasks, work_dir, **kwargs):
        assert len(tasks) == 1
        work_dir = Path(work_dir)
        (work_dir / "logs").mkdir()
        paths = [work_dir / f"database_{kind}.json" for kind in ("workload", "tuning_record")]
        for path in paths:
            path.write_text("test data")
        return SimpleNamespace(path_workload=paths[0], path_tuning_record=paths[1])

    schedule = Mock(side_effect=fake_search)
    monkeypatch.setattr(autotuner, "schedule_tasks_ms", schedule)
    if driver == "tvmc":
        args.insert(2, "--enable-metascheduler")
        monkeypatch.setattr(sys, "argv", ["tvmc", *args])
        assert original._main(args) in (None, 0)
    else:
        assert main(args) == 0
    extract.assert_called_once()
    options = extract.call_args.kwargs
    assert options["executor"].name == "aot"
    assert options["runtime"].name == "crt" and options["runtime"]["system-lib"]
    assert options["module_equality"] == "ignore-ndarray"
    assert options["pass_config"]["relay.qnn.disable_legalize_ops"] == ["qnn.dense"]
    assert options["pass_config"]["relay.backend.use_meta_schedule"]
    assert options["pass_config"]["relay.backend.tir_converter"] == "default"
    assert options["disabled_pass"] == ["FoldConstant"]
    worker = builder.call_args.kwargs
    assert worker["opt_level"] == 2 and worker["disabled_pass"] == ["FoldConstant"]
    assert worker["pass_config"] == {
        "tir.disable_vectorize": target == "c",
        "tir.tflite_double_rounding": True,
        "tir.disable_assert": 1,
    }
    runner_options = runner_factory.call_args.kwargs
    assert runner_options["project_options"] == {"board": "m4"}
    assert runner_options["template_dir"] == str(tmp_path)
    assert runner_options["max_workers"] == worker["max_workers"] == 1
    assert runner_options["evaluator_config"].number == 1
    settings = schedule.call_args.kwargs
    assert settings["runner"] is runner_factory.return_value
    assert settings["builder"] is builder.return_value
    assert settings["trials"] == 7 and settings["max_trials_per_task"] == 3
    assert settings["rules"] == settings["postprocs"] == settings["probs"] == "micro"
    assert settings["module_equality"] == "ignore-ndarray"
    assert (tmp_path / "records_workload.json").read_text() == "test data"
    assert (tmp_path / "records_tuning_record.json").read_text() == "test data"
    unexpected.assert_not_called()


def test_preserve_tvmc_micro_autotvm(tmp_path, project_api, monkeypatch):
    from tvm.driver.tvmc import main as original

    args = [
        "micro",
        "tune",
        "--target",
        "c",
        "-o",
        "records",
        str(tmp_path / "model.tar"),
        "template",
        "--template-dir",
        str(tmp_path),
        "--project-option",
        "board=m4",
    ]
    monkeypatch.setattr(sys, "argv", ["tvmc", *args])
    monkeypatch.setattr(micro.frontends, "load_model", Mock())
    monkeypatch.setattr(micro, "AutoTvmModuleLoader", Mock())
    legacy = Mock()
    monkeypatch.setattr(micro, "tune_model", legacy)
    original._main(args)
    assert legacy.call_args.kwargs["tuner"] == "xgb"
    assert not legacy.call_args.kwargs.get("enable_metascheduler", False)


@pytest.mark.parametrize(
    "target",
    [
        "c",
        "llvm -num-cores=1",
        "c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp",
        "llvm -device=flex_cpu -profile=esp32_p4 -intrinsics=pie",
    ],
)
def test_micro_tune_list(target, tmp_path, monkeypatch, capsys):
    from tvm.contrib.micro.meta_schedule import local_builder_micro, project_runner
    from tvm.driver import flex
    from tvm.driver.tvmc import autotuner

    fail = Mock(side_effect=AssertionError("listing must not start workers or tuning"))
    monkeypatch.setattr(local_builder_micro, "get_local_builder_micro", fail)
    monkeypatch.setattr(project_runner, "ProjectRunner", fail)
    monkeypatch.setattr(autotuner, "schedule_tasks_ms", fail)
    flex.tune(
        _dense(),
        target=target,
        micro_template_dir=str(tmp_path),
        tasks_filter="list",
        include_simple_tasks=True,
    )
    assert "dense" in capsys.readouterr().out
    fail.assert_not_called()


@pytest.mark.parametrize("target", ["c -num-cores=1", "llvm -num-cores=1"])
def test_micro_tune_contexts(target, tmp_path, monkeypatch):
    """Use real rules and extraction, stopping at the first possible search call."""
    from tvm import meta_schedule as ms
    from tvm.driver import flex

    def stop(**kwargs):
        assert len(kwargs["tasks"]) == 1
        context = kwargs["tasks"][0]
        assert "dense" in context.task_name
        assert context.mod["main"]
        assert context.space_generator is not None
        assert kwargs["max_trials_global"] == 2
        assert kwargs["max_trials_per_task"] == 1
        assert kwargs["task_scheduler"] == "round-robin"
        assert kwargs["module_equality"] == "ignore-ndarray"
        assert kwargs["num_trials_per_iter"] == 1
        return ms.database.JSONDatabase(work_dir=kwargs["work_dir"])

    stop = Mock(side_effect=stop)
    monkeypatch.setattr(ms.tune, "tune_tasks", stop)
    prefix = str(tmp_path / "records")
    flex.tune(
        _dense(),
        target=target,
        micro_template_dir=str(tmp_path),
        tuning_records=prefix,
        trials=2,
        trials_single=1,
        metascheduler_scheduler="round-robin",
        metascheduler_module_equality="ignore-ndarray",
        include_simple_tasks=True,
    )
    stop.assert_called_once()
    assert (tmp_path / "records_workload.json").exists()
    assert (tmp_path / "records_tuning_record.json").exists()


@pytest.mark.parametrize("bad", ["--enable-autoscheduler", "--tuner=xgb"])
def test_micro_flex_excludes_legacy_tuners(bad, project_api, tmp_path, monkeypatch, capsys):
    fail = Mock(side_effect=AssertionError("conflicting tuner reached execution"))
    monkeypatch.setattr(micro, "drive_tune", fail)
    args = _micro_args(tmp_path, "c")
    args.insert(2, bad)
    assert main(args) == 2
    assert bad in capsys.readouterr().err
    fail.assert_not_called()


def test_micro_invalid_options(tmp_path):
    from tvm.driver import flex, tvmc
    from tvm.relay.backend import Runtime

    model = _dense()
    with pytest.raises(tvmc.TVMCException, match="requires micro_template_dir"):
        flex.tune(model, target="c", micro_project_options={})
    with pytest.raises(tvmc.TVMCException, match="CRT"):
        flex.tune(model, target="c", micro_template_dir=str(tmp_path), runtime=Runtime("cpp"))
    with pytest.raises(tvmc.TVMCException, match="local MetaSchedule"):
        flex.tune(model, target="c", micro_template_dir=str(tmp_path), rpc_key="remote")
