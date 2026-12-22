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

"""Identity schedule validity, pruning and reusable trivial space."""

import pytest
import tvm
from tvm import meta_schedule as ms, te, tir


@pytest.fixture
def mod():
    x = te.placeholder((8,), name="x")
    y = te.compute((8,), lambda i: x[i] + 1, name="y")
    return tvm.IRModule({"main": te.create_prim_func([x, y])})


@pytest.mark.parametrize("kind", ["json", "memory"])
def test_identity_record(mod, tmp_path, kind):
    def open_db():
        return (
            ms.database.JSONDatabase(work_dir=str(tmp_path))
            if kind == "json"
            else ms.database.MemoryDatabase()
        )

    db = open_db()
    workload = db.commit_workload(mod)
    target = tvm.target.Target("llvm")

    def add(sch, times):
        db.commit_tuning_record(
            ms.database.TuningRecord(sch.trace, workload, times, target, None, 45.5, 3)
        )

    sch = tir.Schedule(mod)
    add(tir.Schedule(mod), [0.001])
    sch.enter_postproc()
    for times in (None, [], [1e10]):
        add(sch, times)
    assert not db.get_top_k(workload, 8)
    add(sch, [0.25])
    if kind == "json":
        db = open_db()
    assert len(db.get_top_k(db.commit_workload(mod), 8)) == 1
    destination = ms.database.MemoryDatabase()
    db.dump_pruned(destination)
    (rec,) = destination.get_all_tuning_records()
    assert len(rec.trace.insts) == 1 and rec.trace.insts[0].kind.name == "EnterPostproc"
    assert rec.space_idx == 3 and float(rec.timestamp) == 45.5
    tvm.ir.assert_structural_equal(destination.query_schedule(mod, target, "main").mod, mod)


def test_trivial_space(mod, tmp_path):
    from tvm.meta_schedule.space_generator import trivial_schedule_space

    space = trivial_schedule_space()
    assert not space.sch_rules and not space.postprocs and not space.mutator_probs
    (sch,) = space.generate_design_space(mod)
    assert [inst.kind.name for inst in sch.trace.insts] == ["GetBlock"]
    tvm.ir.assert_structural_equal(sch.mod, mod)
    sch.enter_postproc()
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    db.commit_tuning_record(ms.database.TuningRecord(sch.trace, db.commit_workload(mod), [0.15]))
    loaded = ms.database.JSONDatabase(work_dir=str(tmp_path))
    dest = ms.database.MemoryDatabase()
    loaded.dump_pruned(dest)
    (rec,) = dest.get_all_tuning_records()
    assert [inst.kind.name for inst in rec.trace.insts] == ["GetBlock", "EnterPostproc"]
    tvm.ir.assert_structural_equal(rec.as_measure_candidate().sch.mod, mod)
