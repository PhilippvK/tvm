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

"""A missing match, deactivated intrinsic or stale candidate must never become a measurement."""
import pytest
import tvm
from tvm import tir, meta_schedule as ms
from tvm.flex.dispatch import compiler as fc, Resources
from leaf_fixtures import updates
from test_dispatch_x60 import ALL, SUB, graph, FLAGS
from test_x60_schedule import fixture


def update(tmp_path, n=128, k=128):
    path = tmp_path / "updates.json"
    path.write_text(updates.profile().to_json())
    return fc.extract(
        graph(128, n, k),
        FLAGS.format(path, "rvv"),
        protocol="native-mlt",
        toolchain="llvm22",
        numerical="signed-exact",
        resources=Resources("native", 8, 1 << 20, {"all": ALL, "ime": SUB}, True),
        deployment=fc.CPUDeployment({"rvv": ALL}, 32, cpu_vector_bytes=dict.fromkeys(ALL, 32)),
        call_cpu_ids={"call0": SUB},
    )


def scheduled(ctx):
    for sch in ctx.generate_design_space():
        sch.enter_postproc()
        if all(post.apply(sch) for post in ctx.space_generator.postprocs):
            yield sch


@pytest.mark.parametrize("kind", ["update", "rvv", "ime1"])
def test_tensorize_before_build(tmp_path, kind):
    ex = update(tmp_path) if kind == "update" else fixture(tmp_path, family=kind)
    task = next(t for t in ex.study.tasks if t.kernel and t.schedule in ("fixed", "panel"))
    ctx = fc.dense_context(ex, task.id, seed=17)
    assert isinstance(ctx, ms.TuneContext)
    done = list(scheduled(ctx))
    assert done
    for sch in done:
        actions = [str(i.kind.name) for i in sch.trace.insts]
        assert "Tensorize" in actions and "SamplePerfectTile" in actions
        assert "Parallel" in actions
        code = sch.mod.script()
        assert "meta_schedule.auto_tensorize" not in code
        assert "call_extern" in code
        entry = ex.assessment.resolution.profile.catalog.get(task.kernel.id)
        if entry.is_panel:
            assert entry.native.symbol in code
            if entry.native.pack_symbol:
                assert entry.native.pack_symbol in code


def test_unmatched_design_is_not_an_update(tmp_path):
    ex = update(tmp_path)
    (task,) = ex.study.tasks
    ctx = fc.dense_context(ex, task.id, seed=13)
    # MLT can legally return the input schedule unmodified. FLEX cannot score that as tensorized.
    sch = tir.Schedule(ex.tasks[task.id].dispatched[0])
    sch.enter_postproc()
    assert not all(p.apply(sch) for p in ctx.space_generator.postprocs)


def test_refuse_nonzero_init(tmp_path):
    ex = update(tmp_path)
    (task,) = ex.study.tasks
    mod = ex.tasks[task.id].dispatched[0]
    func = mod["main"]

    def change(n):
        if isinstance(n, tir.BufferStore) and isinstance(n.value, tir.IntImm):
            return tir.BufferStore(n.buffer, tir.const(1, "int32"), n.indices)

    bad = func.with_body(tir.stmt_functor.ir_transform(func.body, None, change))
    with pytest.raises(ValueError, match="zero"):
        from tvm.flex.dispatch.compiler.auto_dense import contraction

        contraction(
            tvm.IRModule({"main": bad}),
            ex.assessment.resolution.profile.catalog.get(task.kernel.id),
        )
