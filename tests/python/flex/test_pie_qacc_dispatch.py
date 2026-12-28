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

"""Automatic Relay, TOPI and MetaSchedule paths for the two QACC orientations."""

import numpy as np
import pytest
import tvm
from tvm import relay, tir
from tvm.driver import flex
from tvm.flex.intrin import pie

from crt_fixtures import code, compiled, esp_assembly
from test_intrin_pie_loops import target

AXES = ("channels", "positions")


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("pointwise", [False, True])
@pytest.mark.parametrize("reduction", ["update", "initialize"])
def test_auto_aot_qacc(tmp_path, axis, pointwise, reduction):
    """Regular Relay lowering should select, pack and execute both tile orientations."""
    m, n, k = 32, 32, 54 if pointwise else 27
    entry = pie.qacc(k if reduction == "initialize" else 27, axis, reduction=reduction)
    spec = target(tmp_path, [entry])
    rng = np.random.default_rng(411)
    values = rng.integers(-128, 128, (m, k), dtype="int8")
    w = rng.integers(-128, 128, (n, k), dtype="int8")
    expected = values.astype("int32") @ w.astype("int32").T
    if pointwise:
        values = values.reshape(1, 4, 8, k)
        expected = expected.reshape(1, 4, 8, n)
    x = relay.var("x", shape=values.shape, dtype="int8")
    if pointwise:
        y = relay.nn.conv2d(
            x,
            relay.const(w.T.reshape(1, 1, k, n)),
            data_layout="NHWC",
            kernel_layout="HWIO",
            out_dtype="int32",
        )
    else:
        y = relay.nn.dense(x, relay.const(w), out_dtype="int32")
    mod = tvm.IRModule.from_expr(y)
    assert flex.assess(flex.Model(mod, {}), target=spec).layers[0].selected == entry.id
    factory = relay.build(
        mod,
        target=spec,
        runtime=relay.backend.Runtime("crt", {"system-lib": True}),
        executor=relay.backend.Executor("aot"),
    )
    source = code(tmp_path, factory)
    assert "esp.vmulas.s8.qacc" in source
    assert ("esp.ld.qacc" in source) == (reduction == "update")
    compiled(tmp_path, factory, values, expected, 0)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("reduction", ["update", "initialize"])
def test_qacc_trace_and_ms_space(tmp_path, axis, reduction):
    from tvm.flex.dispatch import compiler as fc, space
    from compiler_fixtures import native, one_dense

    entry = pie.qacc(27, axis, reduction=reduction)
    spec = target(tmp_path, [entry])
    ex = fc.extract(
        one_dense(m=64, n=32, k=27),
        spec,
        numerical="signed-int8-acc32",
        toolchain="esp-gcc",
        protocol="p4-test",
        runtime=relay.backend.Runtime("crt", {"system-lib": True}),
        executor=relay.backend.Executor("aot"),
    )
    task = next(t for t in ex.study.tasks if t.schedule == "tensorize")
    assert task.packing == ("NK-kn" if axis == "channels" else "NK-nk")
    mod = ex.tasks[task.id].dispatched[0]
    kernel = fc.kernel_trace(ex, task.id)
    sch = tir.Schedule(mod)
    kernel.apply_to_schedule(sch, remove_postproc=False)
    assert "esp.vmulas.s8.qacc" in tvm.build(sch.mod, target="c").get_source()
    # A synthetic price exercises native database serialization, checked
    # selection and a full host run. It is not a hardware observation.
    db = tvm.meta_schedule.database.MemoryDatabase()
    observation = native(db, ex, task, 1, trace=kernel)
    chosen = fc.build(ex, fc.select(ex, [observation], database=db), database=db)

    def check_clear(factory):
        source = code(tmp_path, factory)
        assert "esp.vmulas.s8.qacc" in source
        assert ("esp.ld.qacc" in source) == (reduction == "update")
        clear = any(
            "flex_packed_dense" in line and "] = 0;" in line for line in source.splitlines()
        )
        assert clear == (reduction == "update")

    check_clear(chosen)
    x = (np.arange(64 * 27, dtype="int8") - 3).reshape((64, 27))
    expected = (
        x.astype("int32") @ np.arange(32 * 27, dtype="int8").reshape(32, 27).astype("int32").T
    )
    compiled(tmp_path, chosen, x, expected, 0)
    generated = []
    space_set = space.create(ex, space.Config(max_schedules=8), seed=22)
    for ctx in space_set.contexts:
        report = ctx.generate()
        assert not report.rejected
        for item in report.candidates:
            if not item.task.startswith(entry.id + ".search."):
                continue
            replay = tir.Schedule(mod)
            item.trace.apply_to_schedule(replay, remove_postproc=False)
            tvm.ir.assert_structural_equal(replay.mod, item.mod)
            assert "esp.vmulas.s8.qacc" in tvm.build(replay.mod, target="c").get_source()
            order = next(o.order for o in report.summary.outcomes if o.digest == item.digest)
            if order not in generated and reduction == "initialize":
                # The shared postprocessor imports C on an outer loop. Check
                # both orderings after replay without changing the trace itself.
                expanded = space_set.extraction
                search = next(t for t in expanded.study.tasks if t.id == item.task)
                history = tvm.meta_schedule.database.MemoryDatabase()
                measured = native(history, expanded, search, 1, trace=item.trace)
                selected = fc.select(expanded, [measured], database=history)
                factory = fc.build(expanded, selected, database=history)
                check_clear(factory)
                compiled(tmp_path, factory, x, expected, 0)
                tvm.ir.assert_structural_equal(replay.mod, item.mod)
            generated.append(order)
    assert set(generated) == {"mn", "nm"}


@pytest.mark.parametrize("axis", AXES)
def test_no_overwrite_of_partial_sum(tmp_path, axis):
    from compiler_fixtures import one_dense

    entry = pie.qacc(27, axis, reduction="initialize")
    assert entry.id != pie.qacc(27, axis).id
    mod = one_dense(m=64, n=32, k=54)
    assert (
        flex.assess(flex.Model(mod, {}), target=target(tmp_path, [entry])).layers[0].selected
        != entry.id
    )


@pytest.mark.parametrize("winner", [0, 1, 2])
def test_common_profile_uses_selected_physical_layout(tmp_path, winner):
    """Different prices must switch the code and weight view, irrespective of entry priority."""
    from tvm.flex.dispatch import compiler as fc
    from compiler_fixtures import native, one_dense

    entries = [pie.choices(32)[0].entry, pie.qacc(32, "channels"), pie.qacc(32, "positions")]
    ex = fc.extract(
        one_dense(m=32, n=32, k=32),
        target(tmp_path, entries),
        numerical="signed-int8-acc32",
        toolchain="esp-gcc",
        protocol="p4-test",
        runtime=relay.backend.Runtime("crt", {"system-lib": True}),
        executor=relay.backend.Executor("aot"),
    )
    tasks = {t.kernel.id: t for t in ex.study.tasks if t.schedule == "tensorize"}
    assert set(tasks) == {e.id for e in entries}
    expected = tasks[entries[winner].id]
    db = tvm.meta_schedule.database.MemoryDatabase()
    observations = [
        native(db, ex, task, 1 if task.id == expected.id else 5, trace=fc.kernel_trace(ex, task.id))
        for task in tasks.values()
    ]
    factory = fc.build(ex, fc.select(ex, observations, database=db), database=db)
    (inv,) = factory.flex_manifest.invocations
    assert inv.task == expected.id
    rng = np.random.default_rng(411)
    x = rng.integers(-128, 128, (32, 32), dtype="int8")
    w = np.arange(32 * 32, dtype="int8").reshape(32, 32)
    compiled(tmp_path, factory, x, x.astype("int32") @ w.astype("int32").T, 0)
    asm = esp_assembly(tmp_path, factory)
    assert ("esp.vmulas.s8.qacc" in asm) == (winner != 0)
    assert ("esp.vmulas.s8.xacc" in asm) == (winner == 0)
