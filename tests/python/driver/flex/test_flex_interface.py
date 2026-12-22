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
"""Cross-driver contract. Never start a tuner, project server or board."""

import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest

import tvm
import tvm.testing
from tvm import relay
from tvm.driver import tvmc
from tvm.driver.tvmc import autotuner, compiler, main as original, micro, runner


def dense_model():
    data = relay.var("x", shape=(1, 3), dtype="float32")
    weight = relay.const(np.array([[1, 2, -3], [4, -5, 6]], dtype="float32"))
    mod = tvm.IRModule.from_expr(relay.Function([data], relay.nn.dense(data, weight)))
    return tvmc.TVMCModel(mod, {})


@pytest.mark.parametrize("driver", ["tvmc", "flex"])
@tvm.testing.requires_llvm
def test_dense_api(tmp_path, driver):
    if driver == "flex":
        from tvm.driver import flex as api
    else:
        api = tvmc
    model = dense_model()
    package = api.compile(model, target="llvm", package_path=str(tmp_path / "model.tar"))
    assert isinstance(package, tvmc.TVMCPackage)
    inputs = {"x": np.array([[1, 2, 3]], dtype="float32")}
    actual = api.run(package, device="cpu", inputs=inputs)
    assert isinstance(actual, tvmc.TVMCResult)
    np.testing.assert_array_equal(actual.outputs["output_0"], [[-4, 12]])


def original_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["tvmc", "--help"])
    with pytest.raises(SystemExit) as exc:
        original._main(["--help"])
    assert exc.value.code == 0
    return capsys.readouterr().out


def test_tvmc_baseline(tmp_path, monkeypatch, capsys):
    assert "tvmc" in original_help(monkeypatch, capsys)
    src = tmp_path / "model.onnx"
    src.touch()
    monkeypatch.setattr(sys, "argv", ["tvmc"])
    monkeypatch.setattr(autotuner.frontends, "load_model", Mock())
    tune = Mock()
    monkeypatch.setattr(autotuner, "tune_model", tune)
    original._main(["tune", "--target", "llvm", "-o", "records", str(src)])
    assert tune.call_args.kwargs["enable_metascheduler"] is False
    assert tune.call_args.kwargs["tuner"] == "xgb"
    if micro.SUPPORT_MICRO:
        argv = ["micro", "create", "work", "model.tar", "template", "--template-dir", "unused"]
        monkeypatch.setattr(sys, "argv", ["tvmc", *argv])
        stub = Mock()
        monkeypatch.setattr(micro.project.TemplateProject, "from_directory", stub)
        monkeypatch.setattr(micro, "get_project_options", Mock(return_value=empty_options()))
        handler = Mock()
        monkeypatch.setattr(micro, "create_project_handler", handler)
        original._main(argv)
        handler.assert_called_once()


def empty_options():
    return dict(generate_project=[], build=[], flash=[], open_transport=[])


def test_cli_isolation(monkeypatch, capsys):
    before = original_help(monkeypatch, capsys)
    registry = tuple(original.REGISTERED_PARSER)
    aliases = (tvmc.load, tvmc.compile, tvmc.run, tvmc.tune)
    from tvm.driver import flex
    from tvm.driver.flex.main import main

    assert (flex.Model, flex.Package, flex.Result) == (
        tvmc.TVMCModel,
        tvmc.TVMCPackage,
        tvmc.TVMCResult,
    )
    poison = ["other-program", "run", "--device", "micro", "/nonexistent"]
    monkeypatch.setattr(sys, "argv", poison)
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == tvm.__version__
    assert main(["--help"]) == 0
    help_text = capsys.readouterr().out
    for cmd in ("compile", "tune", "run", "micro"):
        assert cmd in help_text
        assert main([cmd, "--help"]) == 0
        output = capsys.readouterr().out
        assert f"flex {cmd}" in output
        if cmd == "tune":
            assert "--tuner" not in output
            assert "--enable-autoscheduler" not in output
    assert main(["unsupported"]) == 2
    assert "invalid choice" in capsys.readouterr().err
    assert main([]) == 1
    assert "usage: flex" in capsys.readouterr().err
    assert sys.argv is poison
    assert tuple(original.REGISTERED_PARSER) == registry
    assert (tvmc.load, tvmc.compile, tvmc.run, tvmc.tune) == aliases
    assert original_help(monkeypatch, capsys) == before


def test_compile_config_and_import_error(tmp_path, monkeypatch, capsys):
    from tvm.driver.flex.main import main

    path = tmp_path / "model.tflite"
    path.touch()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"targets": [{"kind": "llvm"}], "opt-level": 2}))
    load, build = Mock(), Mock()
    monkeypatch.setattr(compiler.frontends, "load_model", load)
    monkeypatch.setattr(compiler, "compile_model", build)
    common = ["compile", "--config", str(config), "--tflite-double-rounding", str(path)]
    assert main(common) == 0
    assert build.call_args.kwargs["opt_level"] == 2
    assert load.call_args.kwargs["tflite_double_rounding"] is True
    assert build.call_args.kwargs["tflite_double_rounding"] is True
    assert main([*common, "--opt-level", "1"]) == 0
    assert build.call_args.kwargs["opt_level"] == 1
    load.side_effect = tvmc.TVMCImportError("tflite")
    assert main(common) == 5
    assert "tflite" in capsys.readouterr().err
    assert main(["--config", str(tmp_path / "missing.json"), "compile", str(path)]) == 4
    assert "missing.json" in capsys.readouterr().err


def test_run_config(tmp_path, monkeypatch):
    from tvm.driver.flex.main import main

    config = tmp_path / "run.json"
    config.write_text(json.dumps({"number": 7}))
    callback = Mock(return_value=0)
    monkeypatch.setattr(runner, "drive_run", callback)
    assert main(["--config", str(config), "run", "model.tar"]) == 0
    assert callback.call_args.args[0].number == 7
    assert main(["run", "model.tar", "--number", "2"]) == 0
    assert callback.call_args.args[0].number == 2


def test_tune_api(monkeypatch):
    from tvm.driver import flex

    call = Mock(return_value="records")
    monkeypatch.setattr(tvmc, "tune", call)
    model = dense_model()
    assert flex.tune(model, target="llvm", trials=3) == "records"
    assert call.call_args.kwargs["enable_metascheduler"] is True
    for invalid in [
        {"tuner": "xgb"},
        {"enable_metascheduler": False},
        {"enable_autoscheduler": True},
    ]:
        with pytest.raises(ValueError, match="MetaSchedule"):
            flex.tune(model, target="llvm", **invalid)
    call.assert_called_once()


def test_tune_cli(tmp_path, monkeypatch, capsys):
    from tvm.driver.flex.main import main

    src = tmp_path / "model.onnx"
    src.touch()
    monkeypatch.setattr(autotuner.frontends, "load_model", Mock())
    call = Mock()
    monkeypatch.setattr(autotuner, "tune_model", call)
    args = ["tune", "--target", "llvm", "-o", "records", "--trials", "2", str(src)]
    assert main(args) == 0
    assert call.call_args.kwargs["enable_metascheduler"] is True
    assert call.call_args.kwargs["trials"] == 2
    for bad in [["--enable-autoscheduler"], ["--tuner", "xgb"]]:
        assert main([*args, *bad]) == 2
        assert bad[0] in capsys.readouterr().err
    config = tmp_path / "bad.json"
    config.write_text(json.dumps({"enable-metascheduler": False}))
    assert main(["--config", str(config), *args]) == 4
    assert "MetaSchedule" in capsys.readouterr().err
    call.assert_called_once()


def test_metaschedule_help(capsys):
    from tvm.driver.flex.main import main

    for command in (["tune"], ["micro", "tune"], ["compile"]):
        assert main([*command, "--help"]) == 0
        text = capsys.readouterr().out
        assert "TODO" not in text
        assert "MetaSchedule" in text
        assert "--early-stopping" not in text
        if command[-1] == "tune":
            assert "AutoTVM" not in text


def test_tune_config_and_listing(monkeypatch, tmp_path):
    from tvm.driver.flex.main import main

    path = tmp_path / "model.relay"
    path.touch()
    config = tmp_path / "host.json"
    config.write_text(
        json.dumps(
            {
                "targets": [{"mcpu": "penryn", "num-cores": 2, "kind": "llvm"}],
                "output": str(tmp_path / "history"),
                "trials-single": 6,
                "runtime": {"system-lib": True, "kind": "crt"},
            }
        )
    )
    monkeypatch.setattr(autotuner.frontends, "load_model", Mock())
    tune = Mock()
    monkeypatch.setattr(autotuner, "tune_model", tune)
    assert main(["tune", "--config", str(config), str(path)]) == 0
    args, kwargs = tune.call_args
    assert args[1] == "llvm" and kwargs["trials_single"] == 6
    assert kwargs["tuning_records"] == str(tmp_path / "history")
    options = kwargs["additional_target_options"]["llvm"]
    assert options["mcpu"] == "penryn" and int(options["num-cores"]) == 2
    assert kwargs["runtime"].name == "crt" and kwargs["runtime"]["system-lib"]
    assert main(["tune", "--tasks", "list", str(path)]) == 0
    assert tune.call_args.kwargs["tasks_filter"] == "list"
    assert main(["tune", str(path)]) != 0
    assert tune.call_count == 2


@pytest.mark.parametrize("data", [{"targets": [{}]}, {"runtime": {}}, {"func": "command"}])
def test_bad_configuration(data, tmp_path, capsys):
    from tvm.driver.flex.main import main

    config = tmp_path / "invalid.json"
    config.write_text(json.dumps(data))
    assert main(["--config", str(config), "run", "unused.tar"]) == 4
    assert "config" in capsys.readouterr().err.lower()
