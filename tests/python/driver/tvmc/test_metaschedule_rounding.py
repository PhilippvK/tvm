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
"""Rounding policy propagation across MetaSchedule contexts and fresh builders."""

from functools import partial

import numpy as np
import pytest

import tvm
import tvm.testing
from tvm import meta_schedule as ms, relay, te, tir
from tvm.driver import tvmc
from tvm.driver.tvmc.autotuner import _build_with_pass_context
from tvm.meta_schedule.utils import remove_build_dir


OPTION = "tir.tflite_double_rounding"


@tvm.testing.requires_llvm
@pytest.mark.parametrize("override, expected", [(None, True), (False, False)])
def test_extract_rounding_policy(monkeypatch, override, expected):
    """Observe the actual extraction context, including explicit per-call overrides."""
    x = relay.var("x", shape=(1, 4))
    weight = relay.const(np.ones((4, 4), dtype="float32"))
    mod = tvm.IRModule.from_expr(relay.Function([x], relay.nn.dense(x, weight)))
    integration = ms.relay_integration
    original = integration._extract_task
    seen = []

    def observe(*args):
        seen.append(bool(tvm.transform.PassContext.current().config.get(OPTION)))
        return original(*args)

    monkeypatch.setattr(integration, "_extract_task", observe)
    kwargs = {} if override is None else {"pass_config": {OPTION: override}}
    with tvm.transform.PassContext(config={OPTION: True}):
        tasks = integration.extract_tasks(
            mod, target="llvm -num-cores=1", params={}, include_simple_tasks=True, **kwargs
        )
        assert tvm.transform.PassContext.current().config[OPTION]
    assert tasks
    assert seen == [expected]


@tvm.testing.requires_llvm
def test_double_rounding_in_local_builder():
    """Compile in a worker with no ambient rounding policy, then run the exported module."""
    x = te.placeholder((2,), dtype="int32", name="x")
    y = te.compute(x.shape, lambda i: tir.q_multiply_shift(x[i], 1831844131, 31, -9))
    mod = tvm.IRModule({"main": te.create_prim_func([x, y])})
    build = partial(
        _build_with_pass_context, pass_config={OPTION: True}, opt_level=3, disabled_pass=[]
    )
    builder = ms.builder.LocalBuilder(max_workers=1, f_build=build)
    request = ms.builder.BuilderInput(mod, tvm.target.Target("llvm -num-cores=1"))
    with tvm.transform.PassContext(config={OPTION: False}):
        (result,) = builder.build([request])
        assert not tvm.transform.PassContext.current().config[OPTION]
    assert result.error_msg is None, result.error_msg
    try:
        compiled = tvm.runtime.load_module(result.artifact_path)
        output = tvm.nd.empty((2,), "int32")
        compiled["main"](tvm.nd.array(np.array([35713, -35713], dtype="int32")), output)
        np.testing.assert_array_equal(output.numpy(), [60, -60])
    finally:
        remove_build_dir(result.artifact_path)


@tvm.testing.requires_llvm
@pytest.mark.parametrize("enabled, imported", [(False, False), (True, False), (False, True)])
def test_tvmc_selects_builder_policy(monkeypatch, enabled, imported):
    """Stop at builder selection. No runner, task measurements or search are needed."""
    x = relay.var("x", shape=(2, 8))
    weight = relay.const(np.ones((4, 8), dtype="float32"))
    mod = tvm.IRModule.from_expr(relay.Function([x], relay.nn.dense(x, weight)))
    if imported:
        mod = mod.with_attr(OPTION, True)
    expected = enabled or imported
    model = tvmc.TVMCModel(mod, {})

    class BuilderSelected(Exception):
        pass

    def observe_builder(*, f_build, **kwargs):
        assert f_build.func is _build_with_pass_context
        assert bool(f_build.keywords["pass_config"].get(OPTION)) == expected
        assert bool(tvm.transform.PassContext.current().config.get(OPTION)) == expected
        raise BuilderSelected

    monkeypatch.setattr(ms.runner, "LocalRunner", lambda **kwargs: None)
    monkeypatch.setattr(ms.builder, "LocalBuilder", observe_builder)
    with pytest.raises(BuilderSelected):
        tvmc.tune(
            model,
            target="llvm -num-cores=1",
            enable_metascheduler=True,
            tflite_double_rounding=enabled,
        )
