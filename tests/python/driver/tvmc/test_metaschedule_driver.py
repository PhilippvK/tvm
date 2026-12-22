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
"""Configuration reaching MetaSchedule at the Relay and TIR boundaries."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import tvm
import tvm.testing
from tvm import meta_schedule as ms, relay
from tvm.driver import flex, tvmc
from tvm.driver.flex.main import main
from tvm.driver.tvmc import autotuner, compiler


class StopBeforeSearch(Exception):
    """Stop when all options are known, before any tuning."""


def model():
    data = relay.var("x", shape=(1, 8), dtype="float32")
    weight = relay.const(np.ones((4, 8), dtype="float32"))
    mod = tvm.IRModule.from_expr(relay.Function([data], relay.nn.dense(data, weight)))
    return tvmc.TVMCModel(mod, {})


@pytest.mark.parametrize("with_db", [False, True])
def test_compile_equality(monkeypatch, with_db):
    from tvm.meta_schedule.database import db_utils

    database = ms.database.MemoryDatabase()
    load = Mock(return_value=database)
    memory = Mock(return_value=database)
    monkeypatch.setattr(db_utils, "load_ms_db_wrapper", load)
    monkeypatch.setattr(ms.database, "MemoryDatabase", memory)

    def build(*args, **kwargs):
        config = tvm.transform.PassContext.current().config
        if with_db:
            assert config["relay.backend.use_meta_schedule"]
            assert config["relay.backend.use_meta_schedule_dispatch"] == 2
        raise StopBeforeSearch

    monkeypatch.setattr(compiler, "build", build)
    with pytest.raises(StopBeforeSearch):
        flex.compile(
            model(),
            target="llvm",
            ms_db="db" if with_db else None,
            metascheduler_module_equality="ignore-ndarray",
            metascheduler_dispatch=2,
        )
    if with_db:
        load.assert_called_once_with("db", module_equality="ignore-ndarray")
    else:
        memory.assert_called_once_with(module_equality="ignore-ndarray")


def test_tune_settings(monkeypatch, tmp_path):
    src = tmp_path / "model.tflite"
    src.touch()
    prior = tmp_path / "prior"
    for suffix in ["workload", "tuning_record"]:
        Path(f"{prior}_{suffix}.json").touch()
    monkeypatch.setattr(autotuner.frontends, "load_model", Mock(return_value=model()))
    extract = Mock(return_value=[object()])
    monkeypatch.setattr(ms.relay_integration, "extract_tasks", extract)
    runner, builder = Mock(), Mock()
    monkeypatch.setattr(ms.runner, "LocalRunner", runner)
    monkeypatch.setattr(ms.builder, "LocalBuilder", builder)
    database = Mock()
    monkeypatch.setattr(ms.database, "JSONDatabase", database)
    schedule = Mock(side_effect=StopBeforeSearch)
    monkeypatch.setattr(autotuner, "schedule_tasks_ms", schedule)
    with pytest.raises(StopBeforeSearch):
        main(
            [
                "tune",
                "--target",
                "llvm -num-cores=1",
                "--trials",
                "9",
                "--trials-single",
                "2",
                "--opt-level",
                "2",
                "--disabled-pass",
                "FoldConstant",
                "--tflite-double-rounding",
                "--pass-config",
                "tir.disable_assert=1",
                "--disable-legalize-ops",
                "qnn.dense",
                "--metascheduler-module-equality",
                "anchor-block",
                "--metascheduler-dispatch",
                "2",
                "--metascheduler-strategy",
                "replay_trace",
                "--metascheduler-scheduler",
                "round-robin",
                "--tuning-records",
                str(prior),
                "-o",
                str(tmp_path / "out"),
                str(src),
            ]
        )
    assert isinstance(extract.call_args.args[0], tvm.IRModule)
    options = extract.call_args.kwargs
    assert options["module_equality"] == "anchor-block"
    assert options["opt_level"] == 2
    assert options["disabled_pass"] == ["FoldConstant"]
    cfg = options["pass_config"]
    assert cfg["relay.backend.use_meta_schedule"]
    assert cfg["relay.backend.use_meta_schedule_dispatch"] == 2
    assert cfg["relay.backend.tir_converter"] == "default"
    assert cfg["tir.tflite_double_rounding"] and cfg["tir.disable_assert"]
    assert cfg["relay.qnn.disable_legalize_ops"] == ["qnn.dense"]
    assert database.call_count == 1
    assert database.call_args.kwargs["module_equality"] == "anchor-block"
    tuning = schedule.call_args.kwargs
    assert tuning["module_equality"] == "anchor-block"
    assert tuning["trials"] == 9 and tuning["max_trials_per_task"] == 2
    assert tuning["strategy"] == "replay-trace"
    assert tuning["scheduler"] == "round-robin"
    assert tuning["builder"] == builder.return_value
    assert tuning["runner"] == runner.return_value

    def observe(*_):
        ctx = tvm.transform.PassContext.current()
        assert ctx.opt_level == 2
        assert list(ctx.disabled_pass) == ["FoldConstant"]
        assert ctx.config["tir.disable_assert"] and ctx.config["tir.tflite_double_rounding"]
        assert "relay.qnn.disable_legalize_ops" not in ctx.config

    monkeypatch.setattr(ms.builder.local_builder, "default_build", observe)
    builder.call_args.kwargs["f_build"](None, None, None)


def test_schedule_selection(monkeypatch, tmp_path):
    contexts = Mock(return_value=([], []))
    monkeypatch.setattr(ms.relay_integration, "extracted_tasks_to_tune_contexts", contexts)
    tune = Mock()
    monkeypatch.setattr(ms.tune, "tune_tasks", tune)
    autotuner.schedule_tasks_ms([], str(tmp_path), trials=3, scheduler="round-robin")
    assert tune.call_args.kwargs["task_scheduler"] == "round-robin"


@tvm.testing.requires_llvm
def test_ms_list_only(monkeypatch, capsys):
    """Listing needs extraction only, even when running from a fresh environment."""
    fail = Mock(side_effect=AssertionError("listing must not create workers"))
    monkeypatch.setattr(ms.builder, "LocalBuilder", fail)
    monkeypatch.setattr(ms.runner, "LocalRunner", fail)
    monkeypatch.setattr(autotuner, "schedule_tasks_ms", fail)
    flex.tune(model(), target="llvm -num-cores=1", tasks_filter="list")
    assert "dense" not in capsys.readouterr().out
    flex.tune(model(), target="llvm -num-cores=1", tasks_filter="list", include_simple_tasks=True)
    text = capsys.readouterr().out
    assert "dense" in text and "weight=1" in text
    fail.assert_not_called()


@pytest.mark.parametrize("operation", ["compile", "tune"])
def test_pass_strings(monkeypatch, operation):
    def observe(*args, **kwargs):
        assert list(tvm.transform.PassContext.current().disabled_pass) == [
            "FoldConstant",
            "AlterOpLayout",
        ]
        raise StopBeforeSearch

    monkeypatch.setattr(compiler, "build", observe)
    monkeypatch.setattr(ms.relay_integration, "extract_tasks", observe)
    with pytest.raises(StopBeforeSearch):
        getattr(flex, operation)(
            model(), target="llvm -num-cores=1", disabled_pass="FoldConstant, AlterOpLayout"
        )


def test_repeat_tuning(monkeypatch, tmp_path):
    """Reuse records without clobbering another run's logs or losing empty presets."""
    monkeypatch.setattr(ms.relay_integration, "extract_tasks", Mock(return_value=[object()]))
    monkeypatch.setattr(ms.runner, "LocalRunner", Mock())
    monkeypatch.setattr(ms.builder, "LocalBuilder", Mock())
    observed = []

    def schedule(tasks, work_dir, database, **options):
        observed.append((options["rules"], options["postprocs"], options["probs"]))
        folder = Path(work_dir)
        logs = folder / "logs"
        logs.mkdir()
        (logs / "details.log").write_text(f"run {len(observed)}")
        if database == "json":
            return ms.database.JSONDatabase(work_dir=work_dir)
        assert isinstance(database, ms.database.JSONDatabase)
        return database

    monkeypatch.setattr(autotuner, "schedule_tasks_ms", schedule)
    prefix = str(tmp_path / "records")
    for prior in (None, prefix):
        result = flex.tune(
            model(),
            target="llvm -num-cores=1",
            tuning_records=prefix,
            prior_records=prior,
            metascheduler_rules=[],
            metascheduler_postprocs=[],
            metascheduler_mutator_probs={},
        )
        assert result == prefix
    assert observed == [([], [], {}), ([], [], {})]
    logs = tmp_path / "logs"
    assert (logs / "details.log").read_text() == "run 1"
    assert sorted(p.read_text() for p in logs.rglob("details.log")) == ["run 1", "run 2"]
