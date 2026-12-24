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

"""Signed spatial GEMM, constant packing, TIR scope and evidence checks."""
from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.flex import dispatch as d

from compiler_fixtures import fc, native, get_task
from dispatch_fixtures import assessment
from spatial_fixtures import HOST, run, sample, single


def case(
    mode="local",
    *,
    formats=("NHWC", "HWOI", "NHWC"),
    order="HWI",
    rows=4,
    zero=-5,
    point=False,
    batch=1,
):
    mod, feed, ref = sample(zero=zero, point=point, batch=batch)
    info = assessment(mod, target=HOST)
    work = info.report.workloads[info.report.occurrences[0].workload_id]
    spec = d.conv_layout(work, *formats)
    patch = fc.Im2Col(mode, rows if mode == "local" else 0, order, k_block=16, n_block=3)
    impl = fc.Implementation(layout=spec, im2col=patch)
    ex = single(mod, impl, resources=d.Resources("test", 1, 65536))
    return ex, get_task(ex, "op.spatial"), feed, ref


@pytest.mark.parametrize("kind", ["global", "local"])
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"point": True, "rows": 7, "batch": 2},
        {"formats": ("NCHW", "OHWI", "NCHW"), "order": "IHW", "zero": None},
        {"formats": ("NHWC", "HWIO", "NCHW"), "zero": -128},
    ],
)
def test_patch_replay(kind, kw):
    ex, task, feed, ref = case(kind, **kw)
    db = ms.database.MemoryDatabase()
    trace = fc.im2col_trace(ex, task.id)
    obs = native(db, ex, task, 4, trace=trace)
    plan = fc.select(ex, [obs], database=db)
    assert not plan.errors
    assert plan.assignments["call0"].task == task.id
    assert task.packing == "im2col"
    saved = fc.Selection.from_json(plan.to_json())
    factory = fc.build(ex, saved, database=db)
    np.testing.assert_array_equal(run(factory, feed), ref)
    m = np.prod(ref.shape) // 8
    stride = 16 if kw.get("point") else 32
    assert task.scratch_bytes == (m * stride if kind == "global" else 0)
    assert task.private_bytes == (kw.get("rows", 4) * stride if kind == "local" else 0)
    info = fc.spatial_binding(ex, "op.spatial", "call0")
    assert fc.SpatialBinding.from_json(info.to_json()) == info
    assert info.algorithm == kind and info.task == task.id
    assert info.packed_shape == (3, stride // 16, 3, 16)
    assert info.execution == task.execution
    assert info.input_zero == (kw.get("zero", -5) or 0)


def test_local_identity_and_budget_rejected():
    ex, task, _, _ = case()
    db = ms.database.MemoryDatabase()
    stale = native(db, ex, task, 0.5)
    plan = fc.select(ex, [stale], database=db)
    assert plan.result.estimate.unresolved and "im2col_schedule" in plan.errors[stale.id]
    no_budget = replace(ex.study.snapshot.resources, scratch_bytes=task.private_bytes - 1)
    reduced = replace(
        ex, study=replace(ex.study, snapshot=replace(ex.study.snapshot, resources=no_budget))
    )
    good = native(db, reduced, task, 2, trace=fc.im2col_trace(reduced, task.id))
    assert fc.select(reduced, [good], database=db).result.estimate.unresolved


def test_bad_options_and_inputs():
    for args in [("local", 0), ("global", 1), ("local", 3, "XHW"), ("bad", 7)]:
        with pytest.raises(ValueError):
            fc.Im2Col(*args)
    opt = fc.Im2Col("global")
    with pytest.raises(ValueError, match="kernel"):
        fc.Implementation(kernel="i8_multi4", im2col=opt)
    for kwargs, error in [
        ({"dynamic": True}, "constant"),
        ({"dtype": "float32"}, "int8"),
        ({"groups": 2}, "ordinary"),
        ({"groups": 4}, "ordinary"),
    ]:
        mod, _, _ = sample(**kwargs)
        with pytest.raises(ValueError, match=error):
            single(mod, fc.Implementation(im2col=opt))


def test_scratches_and_native_space():
    for kind in ("global", "local"):
        ex, task, _, _ = case(kind)
        inputs = ex.tasks[task.id].dispatched[0]
        space = fc.im2col_space(ex, task.id)
        choices = space.generate_design_space(inputs)
        assert len(choices) == 1
        scheduled = choices[0].mod
        lowered = tvm.lower(scheduled)["main"]
        storage = []

        def visit(node):
            if isinstance(node, tvm.tir.Allocate):
                storage.append(
                    (
                        node.buffer_var.type_annotation.storage_scope,
                        int(np.prod([int(e) for e in node.extents])),
                    )
                )

        tvm.tir.stmt_functor.post_order_visit(lowered.body, visit)
        expected = task.scratch_bytes + task.private_bytes
        assert storage == [(kind, expected)]
        record = fc.im2col_trace(ex, task.id)
        sch = tvm.tir.Schedule(inputs)
        record.apply_to_schedule(sch, remove_postproc=False)
        tvm.ir.assert_structural_equal(sch.mod, scheduled)
        with pytest.raises((ValueError, tvm.error.TVMError), match="different"):
            space.generate_design_space(ex.tasks[get_task(ex, "op.trivial").id].dispatched[0])


def test_reject_missing_initialization():
    from tvm.flex.dispatch.compiler.spatial import check_initializer
    from tvm import te

    a = te.placeholder((3, 4), "int32", "a")
    k = te.reduce_axis((0, 4), "k")
    b = te.compute((3,), lambda i: te.sum(a[i, k], axis=k), name="flex_patch_conv")
    mod = tvm.IRModule({"main": te.create_prim_func((a, b))})
    with pytest.raises(ValueError, match="initializer"):
        check_initializer(mod)
