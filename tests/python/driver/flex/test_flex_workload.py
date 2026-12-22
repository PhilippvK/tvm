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

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import relay
from tvm.driver import flex, tvmc
from tvm.flex.workload import describe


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
