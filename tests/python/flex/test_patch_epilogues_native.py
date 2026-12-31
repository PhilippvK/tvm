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

"""Fixed and MetaSchedule replays of model-derived spatial epilogues."""
from dataclasses import replace
import pytest
import tvm
from tvm.flex.dispatch import compiler as fc
from test_patch_epilogues import study, assignments


@pytest.mark.parametrize("family", ["rvv", "ime1"])
def test_fixed_and_native_on_residual(tmp_path, family):
    ex = study(tmp_path, family=family)
    tasks = {t.id: t for t in ex.study.tasks}
    selection = assignments(ex, ("call0", "call3"))
    points = {}
    for call in ("call0", "call3"):
        (space,) = fc.convolution_spaces(ex, call, task_ids=[selection[call]], seed=13)
        point = space.candidates()[0]
        assert point.private_bytes == tasks[point.task].private_bytes
        fn = space.lower(point)["main"]
        assert fn.buffer_map[fn.params[-1]].dtype == "int8"
        points[call] = point
    for factory in (
        fc.build_spatial_candidate(ex, selection),
        fc.build_convolution_candidate(ex, selection, schedules=points),
    ):
        inv = factory.flex_manifest.invocations
        assert [x.call for x in inv] == ["call0", "call3", "call6", "call7"]
        assert [e.source for e in inv[2].inputs] == ["call2", "call5"]
        for i, row in enumerate(inv[:2]):
            assert row.covered == tuple(f"call{3*i+j}" for j in range(3))
            (fn,) = factory.function_metadata[row.symbol].tir_primfuncs.values()
            assert fn.buffer_map[fn.params[-1]].dtype == "int8"
            assert (
                tuple(map(int, fn.attrs["tir.cpu_affinity"])) == tasks[row.task].execution.cpu_ids
            )
    bad = dict(selection, call1=assignments(ex, ())["call1"])
    with pytest.raises(ValueError, match="inconsistent"):
        fc.build_spatial_candidate(ex, bad)


def test_foreign_trace_and_metadata(tmp_path):
    ex = study(tmp_path)

    def get_space(study_ex, with_tail):
        key = assignments(study_ex, ("call0",) if with_tail else ())["call0"]
        (space,) = fc.convolution_spaces(study_ex, "call0", task_ids=[key], seed=7)
        return space

    here = get_space(ex, True)
    plain = get_space(ex, False)
    shifted = get_space(study(tmp_path, change=8), True)
    point = here.candidates()[0]
    for other in (plain, shifted):
        assert other.contract != here.contract
        assert not tvm.ir.structural_equal(other.context.mod, here.context.mod)
        with pytest.raises(ValueError):
            other.lower(point)
        with pytest.raises(ValueError):
            other.resolve(point)
        with pytest.raises(ValueError):
            here.lower(other.candidates()[0])
    with pytest.raises(ValueError, match="stale"):
        here.lower(replace(point, private_bytes=point.private_bytes - 4))
    with pytest.raises(ValueError, match="wrong"):
        fc.build_convolution_candidate(ex, assignments(ex, ()), schedules={"call0": point})


@pytest.mark.parametrize("kernel", [1, 3])
def test_mixed_fixed_and_native_fused(tmp_path, kernel):
    ex = study(tmp_path, kernel=kernel)
    assignments_all = assignments(ex, ("call0", "call3"))
    (s,) = fc.convolution_spaces(ex, "call3", task_ids=[assignments_all["call3"]], seed=4)
    point = s.candidates()[0]
    assert point.private_bytes == 4 * 16 * 4 + (4 * 16 * 9 if kernel == 3 else 0)
    assert point.access == ("local" if kernel == 3 else "view")
    graph = fc.build_convolution_candidate(ex, assignments_all, schedules={"call3": point})
    a, b, _, _ = graph.flex_manifest.invocations
    assert a.candidate == a.task and b.candidate == point.key
    assert a.covered == ("call0", "call1", "call2") and b.covered == ("call3", "call4", "call5")
    assert b.inputs[0].source == "call2"
    assert sum(1 for r in graph.flex_manifest.invocations if r.covered) == 2
