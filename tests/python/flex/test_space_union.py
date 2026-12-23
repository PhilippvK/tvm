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

"""Two physical providers can share only a reversible, fixed computation."""

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor
from tvm.flex.dispatch import space
from tvm.flex.intrin.tensorize import register

from compiler_fixtures import extract, fc, get_task, one_dense
from space_fixtures import choose, observation, option_target


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_options_share_a_real_context_and_replay_both_providers(tmp_path, kind):
    ex = extract(one_dense(), target=option_target(tmp_path / "local", kind))
    before = ex.study.to_json()
    a = get_task(ex, "call0.i8_multi4")
    b = get_task(ex, "call0.unrolled")
    assert a.tir != b.tir and not space.differences(ex, a.id, b.id)
    separate = space.create(ex, space.Config(union=False), seed=4)
    union = space.create(ex, seed=4)
    assert len(separate.contexts) == 3 and len(union.contexts) == 2
    assert before == ex.study.to_json()
    prepared = union.extraction
    a, b = [get_task(prepared, "call0." + label) for label in ("i8_multi4", "unrolled")]
    ctx = union.for_task(a.id)
    assert ctx is union.for_task(b.id)
    assert set(ctx.tasks) == {a.id, b.id}
    assert len(ctx.context.space_generator.space_generators) == 4
    assert (
        len(ctx.context.space_generator.postprocs)
        == len(ctx.context.space_generator.mutator_probs)
        == 1
    )
    assert len(ctx.links) == 2
    db = ms.database.MemoryDatabase()
    obs = []
    for i, task in enumerate((a, b)):
        candidate = choose(ctx, task.id)
        bound = register(prepared.assessment.resolution, task.kernel.id)
        assert bound.artifact.symbol in candidate.mod.script()
        obs.append(observation(db, union, candidate, 5 - i))
        selection = fc.select(prepared, [obs[-1]], database=db)
        assert not selection.errors and selection.assignments["call0"].task == task.id
        factory = fc.build(prepared, selection, database=db)
        (call,) = factory.flex_manifest.invocations
        prim = next(iter(factory.function_metadata[call.symbol].tir_primfuncs.values()))
        assert bound.artifact.symbol in prim.script()
        if kind == "c":
            output = str(tmp_path / (task.kernel.id + ".so"))
            factory.export_library(output, cc="gcc")
            factory = tvm.runtime.load_module(output)
        graph = graph_executor.GraphModule(factory["default"](tvm.cpu()))
        data = np.arange(24, dtype="int8").reshape(3, 8) - 13
        graph.run(x=data)
        np.testing.assert_array_equal(
            graph.get_output(0).numpy(),
            data.astype("int32") @ np.arange(32, dtype="int32").reshape(4, 8).T,
        )
    assert db.get_all_tuning_records()[0].workload.same_as(db.get_all_tuning_records()[1].workload)
    result = fc.select(prepared, obs, database=db).result
    assert result.assignments["call0"].task == b.id and result.estimate.total_us == pytest.approx(4)
    with pytest.raises(ValueError, match="stale"):
        fc.build(separate.extraction, selection, database=db)


def test_changed_and_missing_provider_do_not_reuse_winning_trace(tmp_path):
    study = space.create(extract(one_dense(), target=option_target(tmp_path / "local")), seed=73)
    ex = study.extraction
    task = get_task(ex, "call0.unrolled")
    candidate = choose(study.for_task(task.id), task.id)
    db = ms.database.MemoryDatabase()
    obs = observation(db, study, candidate, 1)
    original = fc.select(ex, [obs], database=db)
    assert not original.errors
    for new_base in (
        extract(one_dense()),
        extract(one_dense(), target=option_target(tmp_path / "changed", changed=True)),
    ):
        updated = space.prepare(new_base, seed=73)
        rejected = fc.select(updated, [obs], database=db)
        assert "catalog" in rejected.errors[obs.id]
        assert "unknown_task" in rejected.errors[obs.id]
        assert not rejected.scheduled
        with pytest.raises(ValueError, match="stale"):
            fc.build(updated, original, database=db)
