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

"""Arithmetic contracts for planned QNN lowering, signedness and late rounding."""

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms
from tvm.contrib import graph_executor
from tvm.flex import dispatch as d

from compiler_fixtures import CPU, extract, fc, get_task, native

SCALAR = CPU.split(" -intrinsics")[0]
qnn = relay.qnn.op


def execute(tmp_path, ex, plan, db, inputs, *, fixed=False):
    factory = fc.build_default(ex) if fixed else fc.build(ex, plan, database=db)
    if ex.target.kind.name == "c":
        path = str(tmp_path / ("fixed.so" if fixed else "replay.so"))
        factory.export_library(path, cc="gcc")
        factory = tvm.runtime.load_module(path)
    graph = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    graph.run(**inputs)
    return graph.get_output(0).numpy()


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("zero", [128, 127])
def test_centered_inputs_and_nonzero_compensation(tmp_path, kind, zero):
    values = np.resize(np.array([0, 127, 128, 255, 1, 254], dtype="uint8"), (3, 8))
    w = np.resize(np.array([0, 255, 127, 128, 3, 200], dtype="uint8"), (4, 8))
    x = relay.var("x", shape=values.shape, dtype="uint8")
    call = qnn.dense(
        x,
        relay.const(w),
        relay.const(128),
        relay.const(np.full(4, zero, "int32")),
        relay.const(0.125),
        relay.const(np.array([0.25, 0.5, 0.125, 0.25], "float32")),
        units=4,
        out_dtype="int32",
    )
    mod = tvm.IRModule.from_expr(call)
    ex = extract(mod, target=CPU.replace("llvm", kind))
    db = ms.database.MemoryDatabase()
    if zero == 128:
        task = get_task(ex, "call0.i8_multi4")
        obs = native(db, ex, task, 1, trace=fc.kernel_trace(ex, task.id))
    else:
        assert all(t.kernel is None for t in ex.study.tasks)
        obs = native(db, ex, get_task(ex, "call0.scalar"), 1)
    plan = fc.select(ex, [obs], database=db)
    ref = (values.astype("int32") - 128) @ (w.astype("int32") - zero).T
    for fixed in (False, True):
        np.testing.assert_array_equal(
            execute(tmp_path, ex, plan, db, {"x": values}, fixed=fixed), ref
        )


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_tflite_ties_clipping_and_conflicting_policy(tmp_path, kind):
    values = np.array(
        [-4096, -1000, -14, -13, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 13, 14, 1000, 4096], "int32"
    )
    x = relay.var("x", shape=values.shape, dtype="int32")

    def model(**opts):
        return tvm.IRModule.from_expr(
            qnn.requantize(
                x,
                relay.const(0.375),
                relay.const(0),
                relay.const(1.0),
                relay.const(0),
                out_dtype="int8",
                **opts,
            )
        )

    mod = model().with_attr("tir.tflite_double_rounding", True)
    ex = extract(mod, target=SCALAR.replace("llvm", kind), numerical="tflite-int8-v1")
    task = get_task(ex, "call0.scalar")
    assert ex.assessment.report.tflite_double_rounding
    assert "q_multiply_shift" in ex.tasks[task.id].dispatched[0].script()
    db = ms.database.MemoryDatabase()
    obs = native(db, ex, task, 2)
    plan = fc.select(ex, [obs], database=db)
    high = (values.astype("int64") * 3 + 2) // 4
    expected = np.clip(np.sign(high) * ((np.abs(high) + 1) // 2), -128, 127).astype("int8")
    for fixed in (False, True):
        np.testing.assert_array_equal(
            execute(tmp_path, ex, plan, db, {"x": values}, fixed=fixed), expected
        )
    with pytest.raises(ValueError, match="rounding"):
        extract(mod, pass_config={"tir.tflite_double_rounding": False})
    plain = extract(model(), target=SCALAR, numerical="ordinary-int8-v1")
    with pytest.raises(ValueError, match="stale"):
        fc.build(plain, plan, database=db)
    with pytest.raises((ValueError, tvm.error.TVMError), match="rounding"):
        extract(model(rounding="TONEAREST").with_attr("tir.tflite_double_rounding", True))


def test_unequal_scale_qoperator_and_qdq_cannot_share_observations(tmp_path):
    x = relay.var("x", shape=(4,), dtype="int8")
    s = relay.const(0.25)
    out = relay.const(1.0)
    z = relay.const(0)
    qop = qnn.add(x, x, s, z, s, z, out, z)
    decoded = qnn.dequantize(x, s, z)
    qdq = qnn.quantize(decoded + decoded, out, z, out_dtype="int8")
    values = np.array([2, -2, 6, -6], "int8")
    plans = []
    for expr, expected in [(qop, [2, 0, 4, -2]), (qdq, [1, -1, 3, -3])]:
        ex = extract(tvm.IRModule.from_expr(expr), target=SCALAR)
        db = ms.database.MemoryDatabase()
        obs = [native(db, ex, get_task(ex, r.id + ".scalar"), 2) for r in ex.study.regions]
        plan = fc.select(ex, obs, database=db)
        np.testing.assert_array_equal(
            execute(tmp_path, ex, plan, db, {"x": values}), np.array(expected, "int8")
        )
        plans.append(plan)
    assert plans[0].result.study.snapshot.source != plans[1].result.study.snapshot.source
    with pytest.raises(ValueError, match="stale"):
        fc.build(ex, plans[0], database=db)


def test_per_channel_qnn_layout_and_scoped_legalization(tmp_path):
    x = relay.var("x", shape=(1, 4, 2, 3), dtype="int8")
    data = np.arange(24, dtype="int8").reshape(1, 4, 2, 3) - 11
    w = np.arange(16, dtype="int8").reshape(4, 4, 1, 1) - 7
    call = qnn.conv2d(
        x,
        relay.const(w),
        relay.const(0),
        relay.const(np.zeros(4, "int32")),
        relay.const(0.25),
        relay.const(np.array([0.125, 0.25, 0.5, 0.125], "float32")),
        channels=4,
        kernel_size=(1, 1),
        data_layout="NCHW",
        kernel_layout="OIHW",
        out_dtype="int32",
    )
    mod = tvm.IRModule.from_expr(call)
    ordinary = extract(mod)
    work = next(iter(ordinary.assessment.report.workloads.values()))
    spec = d.conv_layout(work, "NHWC", "HWIO")
    assert spec.axes["weight"] == (3,)
    group = fc.Group(
        "Q", ("call0",), [fc.Alternative("y", [fc.Implementation(kernel="i8_multi4", layout=spec)])]
    )
    outer = tvm.transform.PassContext.current()
    for disable in (True, False):
        ex = extract(mod, groups=[group], conversion_us=1, disable_qnn_legalize=disable)
        assert all(task.disable_qnn_legalize == disable for task in ex.study.tasks)
        task = get_task(ex, "Q.y")
        db = ms.database.MemoryDatabase()
        obs = native(db, ex, task, 1, trace=fc.kernel_trace(ex, task.id))
        plan = fc.select(ex, [obs], database=db)
        expected = np.einsum("nchw,oc->nohw", data.astype("int32"), w[:, :, 0, 0].astype("int32"))
        for fixed in (False, True):
            np.testing.assert_array_equal(
                execute(tmp_path, ex, plan, db, {"x": data}, fixed=fixed), expected
            )
        assert tvm.transform.PassContext.current().same_as(outer)
        if disable:
            previous = plan
        else:
            with pytest.raises(ValueError, match="stale"):
                fc.build(ex, previous, database=db)


def test_explicit_and_inherited_quantization_options_are_isolated():
    key = "relay.qnn.disable_legalize_ops"
    rounding = "tir.tflite_double_rounding"
    config = {key: ["qnn.conv2d", "qnn.dense"], rounding: True}
    with tvm.transform.PassContext(config=dict(config)) as ctx:
        ex = extract()
        assert ex.config[rounding] is True and set(ex.config[key]) == set(config[key])
        assert all(t.disable_qnn_legalize and t.canonicalize for t in ex.study.tasks)
        again = extract(pass_config=config)
        assert again.study == ex.study
        assert fc.Selection.from_json(fc.select(ex, []).to_json()) == fc.select(again, [])
        overridden = extract(pass_config={rounding: False}, disable_qnn_legalize=False)
        assert not overridden.config
        with pytest.raises(ValueError, match="conflicting"):
            extract(pass_config=config, disable_qnn_legalize=False)
        with pytest.raises(ValueError, match="boolean"):
            extract(pass_config={rounding: "false"})
        with pytest.raises(ValueError, match="together"):
            extract(pass_config={key: ["qnn.dense"]})
        assert tvm.transform.PassContext.current().same_as(ctx)
    assert config == {key: ["qnn.conv2d", "qnn.dense"], rounding: True}
    assert extract().study == overridden.study
