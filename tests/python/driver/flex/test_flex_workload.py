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

"""Exercise workload inspection without changing default TVMC behavior."""

import json
import subprocess
import sys

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import relay
from tvm.driver import flex, tvmc
from tvm.driver.flex.main import main
from tvm.flex.workload import Report, describe


def dense_model():
    x = relay.var("x", shape=(1, 3))
    w = relay.var("w", shape=(2, 3))
    expr = relay.nn.dense(x, w)
    return flex.Model(
        tvm.IRModule.from_expr(relay.Function([x, w], expr)),
        {"w": np.arange(6, dtype="float32").reshape(2, 3)},
    )


def test_api_and_flag_semantics():
    model = dense_model()
    assert flex.describe(model) == describe(model.mod, model.params)
    model.mod = model.mod.with_attr("tir.tflite_double_rounding", True)
    assert flex.describe(model).tflite_double_rounding
    assert flex.describe(model, tflite_double_rounding=False).tflite_double_rounding
    assert flex.describe(model).source_format == "relay"


@tvm.testing.requires_llvm
def test_opt_in_compile_and_tune(tmp_path, capsys):
    model = dense_model()
    baseline = describe(model.mod, model.params)
    before = model.mod.astext()
    reports = []
    package = flex.compile(
        model,
        target="llvm",
        workload_callback=reports.append,
        package_path=str(tmp_path / "dense.tar"),
    )
    assert reports == [baseline] and model.mod.astext() == before
    result = flex.run(package, device="cpu", inputs={"x": np.ones((1, 3), "float32")})
    np.testing.assert_array_equal(result.outputs["output_0"], [[3, 12]])
    assert (
        flex.tune(
            model,
            target="llvm -num-cores=1",
            tasks_filter="list",
            tuning_records=str(tmp_path / "history"),
            workload_callback=reports.append,
        )
        is None
    )
    assert "Available MetaSchedule tasks" in capsys.readouterr().out
    assert reports == [baseline, baseline] and model.mod.astext() == before
    assert not (tmp_path / "history").exists()


@tvm.testing.requires_llvm
def test_callbacks_before_transforms_and_effective_policy(tmp_path):
    model = dense_model()
    actual = []

    class Stop(Exception):
        pass

    def capture(report):
        actual.append(report)
        raise Stop

    with pytest.raises(Stop):
        tvmc.compile(
            model,
            target="llvm",
            pass_context_configs=["tir.tflite_double_rounding=1"],
            mixed_precision=True,
            workload_callback=capture,
            package_path=str(tmp_path / "x.tar"),
        )
    with pytest.raises(Stop):
        flex.tune(
            model,
            target="llvm -num-cores=1",
            tasks_filter="list",
            tflite_double_rounding=True,
            workload_callback=capture,
        )
    assert len(actual) == 2 and actual[0] == actual[1]
    assert actual[0].tflite_double_rounding and actual[0].inputs[0].outputs[0].dtype == "float32"
    assert not (tmp_path / "x.tar").exists()


def test_lazy_cli_and_default_compilation():
    code = """
import sys
import tempfile
from pathlib import Path
import tvm
from tvm.driver import flex
from tvm.driver.flex.main import main
for args in (["--help"], ["workload","--help"], ["workload","show","--help"]):
    assert main(args) == 0
assert "tvm.driver.tvmc" not in sys.modules
assert "tvm.flex.workload" not in sys.modules
x = tvm.relay.var("x",shape=(1,3))
model = flex.Model(tvm.IRModule.from_expr(tvm.relay.add(x,x)),{})
with tempfile.TemporaryDirectory() as root:
    flex.compile(model,target="llvm",package_path=str(Path(root)/"model.tar"))
    flex.tune(model,target="llvm -num-cores=1",tasks_filter="list",include_simple_tasks=True)
assert "tvm.flex.workload" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_relay_inspection_never_manufactures_weights(tmp_path, capsys):
    model = dense_model()
    path = tmp_path / "model.relay"
    path.write_text(model.mod.astext(show_meta_data=True))
    args = ["workload", "show", str(path), "--json"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert main(args) == 0 and capsys.readouterr().out == text
    report = Report.from_json(text)
    assert [i.name for i in report.inputs] == ["x", "w"] and not report.constants
    assert main(args + ["--input-shapes", "x:[1,3]"]) == 0
    assert Report.from_json(capsys.readouterr().out) == report
    loaded = flex.load(str(path), generate_missing_params=False)
    assert flex.describe(loaded) == report
    legacy = tvmc.load(str(path), shape_dict={"x": [1, 3]})
    assert set(legacy.params) == {"w"}


def test_cli_summary_and_config(tmp_path, capsys):
    x = relay.var("x", shape=(1, 3), dtype="int8")
    a = relay.const(np.array([[0, 1, -1], [0, 2, 3]], "int8"))
    y = relay.nn.dense(x, a, out_dtype="int32")
    path = tmp_path / "with_weights.txt"
    path.write_text(tvm.IRModule.from_expr(y).astext(show_meta_data=True))
    args = ["workload", "show", str(path)]
    assert main(args + ["--model-format", "relay"]) == 0
    text = capsys.readouterr().out
    for term in ("call0", "dense", "int8", "int32", "MACs", "int4", "6 B", "3 B"):
        assert term in text
    config = tmp_path / "options.json"
    config.write_text(json.dumps({"model-format": "relay", "input-shapes": "x:[1,3]"}))
    assert main(["--config", str(config), *args, "--json"]) == 0
    report = Report.from_json(capsys.readouterr().out)
    assert report.occurrences[0].weight.analysis.raw_bytes == 6


def test_cli_errors_and_optional_deps(tmp_path, monkeypatch, capsys):
    path = tmp_path / "broken.relay"
    path.write_text("invalid")
    for args, code in [
        ([], 2),
        (["show"], 2),
        (["other"], 2),
        (["show", str(path)], 4),
        (["show", str(tmp_path / "missing.onnx")], 4),
        (["show", str(path), "--input-shapes", "oops"], 2),
        (["show", str(path), "--model-format", "wrong"], 2),
    ]:
        assert main(["workload", *args]) == code
        io = capsys.readouterr()
        assert io.err and not io.out and "Traceback" not in io.err
    onnx_file = tmp_path / "missing.onnx"
    onnx_file.touch()
    monkeypatch.setitem(sys.modules, "onnx", None)
    assert main(["workload", "show", str(onnx_file)]) == 5
    assert "onnx" in capsys.readouterr().err
