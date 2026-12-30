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

"""Only native local patch schedules and changed fixed updates need fresh measurements."""
from dataclasses import replace

import pytest
import tvm
from tvm import meta_schedule as ms, tir
from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.compiler import convolution_plan, patch_panel
from tvm.flex.dispatch.model import _digest

from test_convolution_update import update_case
from test_x60_patch import example


def old_group(ex, task):
    """The P3AA group had only the physical contract and its ordered implementations."""
    physical, region = convolution_plan.bind(ex, task, "call0")
    return _digest("conv.group", (physical, ((task.id, region.identity),)))


def test_old_native_history_is_not_a_measurement_of_the_new_patch(tmp_path):
    ex, _, _ = example(tmp_path, n=32, independent=True, stride=2)
    (task,) = [t for t in ex.study.tasks if t.kernel]
    (space,) = fc.convolution_spaces(ex, "call0")
    candidate = space.candidates()[0]
    assert candidate.access == "local" and "patch_gather" not in task.options
    # Keep operand identity and legal trace unchanged. Change only the workload tag.
    old = old_group(ex, task)
    fn = space.context.mod["main"].with_attr("flex.convolution", old)
    mod = tvm.IRModule({"main": fn})
    sch = tir.Schedule(mod)
    candidate.trace.apply_to_schedule(sch, remove_postproc=False)
    directory = str(tmp_path)
    db = ms.database.JSONDatabase(work_dir=directory)
    db.commit_tuning_record(
        ms.database.TuningRecord(
            sch.trace,
            db.commit_workload(mod),
            [1e-9],
            space.context.target,
            ms.arg_info.ArgInfo.from_prim_func(fn),
        )
    )
    del db
    db = ms.database.JSONDatabase(work_dir=directory)
    assert len(db) == 1 and space.ranked(db) == ()
    assert old != space.contract and not db.has_workload(space.context.mod)
    with pytest.raises(ValueError):
        space.resolve(sch)
    with pytest.raises(ValueError):
        space.lower(replace(candidate, contract=old))
    space.commit(db, candidate, [1e-3])
    del db
    db = ms.database.JSONDatabase(work_dir=directory)
    assert len(db) == 2
    ((score, selected),) = space.ranked(db)
    assert score == pytest.approx(1e-3) and selected.key == candidate.key


def test_materialized_fixed_update_gets_a_new_task_digest(tmp_path):
    ex = update_case(tmp_path)
    (task,) = [t for t in ex.study.tasks if t.kernel]
    assert task.options.get("patch_gather")
    legacy = replace(task, options={k: v for k, v in task.options.items() if k != "patch_gather"})
    legacy = replace(legacy, id=f"{task.kernel.id}.fixed.{legacy.digest[:16]}")
    assert legacy.digest != task.digest and legacy.id != task.id
    work = ex.assessment.report.workloads[task.bindings[0].workload]
    for options in (legacy.options, dict(task.options, patch_gather="unknown")):
        with pytest.raises(ValueError, match="gather"):
            patch_panel.validate(ex.assessment.resolution, replace(task, options=options), work)


@pytest.mark.parametrize("kind", ["panel", "update", "crt"])
def test_unaffected_group_identity(tmp_path, kind):
    if kind == "update":
        ex = update_case(tmp_path, kernel=1, channels=16)
    elif kind == "panel":
        ex, _, _ = example(tmp_path, kh=1, channels=16, independent=True)
    else:
        from test_convolution_space import make

        ex, *_ = make(tmp_path, "positions", 0, "initialize", 3, 1, 7)
    (task,) = [t for t in ex.study.tasks if t.kernel]
    (space,) = fc.convolution_spaces(ex, "call0", task_ids=(task.id,))
    assert space.contract == old_group(ex, task)
    assert "patch_gather" not in task.options
    assert space.candidates()[0].access == ("local" if kind == "crt" else "view")


def test_strided_local_panel_rejects_an_earlier_span_contract(tmp_path):
    ex, _, _ = example(tmp_path, n=32, independent=True, stride=2)
    (task,) = [t for t in ex.study.tasks if t.kernel]
    (space,) = fc.convolution_spaces(ex, "call0")
    physical, region = convolution_plan.bind(ex, task, "call0")
    previous = _digest(
        "conv.group", (physical, ((task.id, region.identity),), patch_panel.GATHER_VERSION)
    )
    assert space.contract != previous
    candidate = space.candidates()[0]
    with pytest.raises(ValueError):
        space.lower(replace(candidate, contract=previous))
