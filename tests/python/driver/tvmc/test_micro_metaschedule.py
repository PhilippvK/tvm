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
"""CRT MetaSchedule integration tests. No project server or board is required."""

from concurrent.futures import Future
from pathlib import Path
import tarfile
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import tvm
import tvm.testing
from tvm import meta_schedule as ms, te, tir
from tvm.driver.tvmc import micro
from tvm.meta_schedule.utils import remove_build_dir


pytestmark = pytest.mark.skipif(not micro.SUPPORT_MICRO, reason="microTVM unavailable")


def workload():
    x = te.placeholder((2,), dtype="int32")
    y = te.compute(x.shape, lambda i: tir.q_multiply_shift(x[i], 1831844131, 31, -9))
    return tvm.IRModule({"main": te.create_prim_func([x, y])})


def test_builder_context(monkeypatch):
    from tvm.contrib.micro.meta_schedule import local_builder_micro as builders

    def observe(mod, target, runtime):
        assert runtime.name == "crt" and runtime["system-lib"]
        assert mod["main"].attrs["global_symbol"] == "default_function"
        ctx = tvm.transform.PassContext.current()
        assert ctx.opt_level == 1
        assert ctx.config["tir.disable_assert"]
        assert list(ctx.disabled_pass) == ["tir.UnrollLoop"]
        return mod

    monkeypatch.setattr(builders, "tvm_build", observe)
    monkeypatch.setattr(builders, "LocalBuilder", Mock())
    cfg = {"tir.disable_assert": True}
    builders.get_local_builder_micro(
        pass_config=cfg,
        opt_level=1,
        disabled_pass=["tir.UnrollLoop"],
        max_workers=1,
        timeout_sec=30,
    )
    opts = builders.LocalBuilder.call_args.kwargs
    assert opts["max_workers"] == 1 and opts["timeout_sec"] == 30
    cfg.clear()
    opts["f_build"](workload(), tvm.target.Target("c"), None)
    assert "tir.disable_assert" not in tvm.transform.PassContext.current().config


def test_crt_builder_in_fresh_workers(tmp_path):
    """Compile the C in each archive on the host and verify a signed double-rounding tie."""
    from tvm.contrib import cc
    from tvm.contrib.micro.meta_schedule.local_builder_micro import get_local_builder_micro

    option = "tir.tflite_double_rounding"
    for enabled in (False, True):
        settings = {option: enabled, "tir.disable_vectorize": True}
        builder = get_local_builder_micro(
            max_workers=1, timeout_sec=90, pass_config=settings, opt_level=3, disabled_pass=[]
        )
        with tvm.transform.PassContext(config={option: not enabled}):
            request = ms.builder.BuilderInput(workload(), tvm.target.Target("c"))
            (result,) = builder.build([request])
            assert bool(tvm.transform.PassContext.current().config[option]) != enabled
        assert result.error_msg is None, result.error_msg
        try:
            with tarfile.open(result.artifact_path) as archive:
                files = [m for m in archive.getmembers() if m.name.endswith(".c")]
                sources = []
                for i, member in enumerate(files):
                    source = tmp_path / f"code_{i}.c"
                    source.write_bytes(archive.extractfile(member).read())
                    sources.append(str(source))
            library = str(tmp_path / f"worker_{enabled}.so")
            includes = ["-I" + path for path in tvm._ffi.libinfo.find_include_path()]
            cc.create_shared(library, sources, options=includes, cc="cc")
            module = tvm.runtime.load_module(library)
            x = tvm.nd.array(np.array([35713, -35713], dtype="int32"))
            y = tvm.nd.empty((2,), "int32")
            module["default_function"](x, y)
            np.testing.assert_array_equal(y.numpy(), [60, -60] if enabled else [59, -59])
        finally:
            remove_build_dir(result.artifact_path)


def test_project_runner(tmp_path, monkeypatch):
    from tvm.contrib.micro.meta_schedule import project_runner as project

    projected = Mock()
    session = MagicMock()
    session.device = tvm.cpu()
    runtime = session.get_system_lib.return_value
    runtime.time_evaluator.return_value.return_value.results = [0.25, 0.125]
    entered = MagicMock()
    entered.__enter__.return_value = session
    monkeypatch.setattr(tvm.micro, "Session", Mock(return_value=entered))
    generate = Mock(return_value=projected)
    monkeypatch.setattr(tvm.micro.project, "generate_project_from_mlf", generate)
    pool = Mock()
    monkeypatch.setattr(project, "PopenPoolExecutor", pool)

    def invoke(func, *args):
        future = Future()
        try:
            future.set_result(func(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    pool.return_value.submit.side_effect = invoke
    config = ms.runner.EvaluatorConfig(number=2, repeat=2, min_repeat_ms=3)
    runner = project.ProjectRunner(str(tmp_path), {"board": "example"}, config, 1, 90)
    pool.assert_called_once_with(max_workers=1, timeout=90)
    tensors = [ms.arg_info.TensorInfo("int8", [1, 4]), ms.arg_info.TensorInfo("int32", [2])]
    item = ms.runner.RunnerInput("artifact.tar", "cpu", tensors)
    (future,) = runner.run([item])
    result = future.result()
    assert result.error_msg is None, result.error_msg
    assert list(map(float, result.run_secs)) == [0.25, 0.125]
    template, work, mlf, options = generate.call_args.args
    assert str(template) == str(tmp_path)
    assert not Path(work).exists()
    assert mlf == "artifact.tar" and options == {"board": "example"}
    projected.build.assert_called_once_with()
    projected.flash.assert_called_once_with()
    tvm.micro.Session.assert_called_once_with(projected.transport.return_value)
    entered.__exit__.assert_called_once()
    params = runtime.time_evaluator.call_args.kwargs
    assert params["func_name"] == "default_function"
    assert (params["number"], params["repeat"], params["min_repeat_ms"]) == (2, 2, 3)
    assert [str(x.dtype) for x in runtime.time_evaluator.return_value.call_args.args] == [
        "int8",
        "int32",
    ]

    projected.build.side_effect = RuntimeError("firmware build failed")
    (future,) = runner.run([item])
    failure = future.result()
    assert failure.run_secs is None
    assert "firmware build failed" in failure.error_msg
    assert projected.flash.call_count == 1
    assert not Path(generate.call_args.args[1]).exists()
