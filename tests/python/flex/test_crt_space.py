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

"""Native scheduling of complete CRT implementations, including packing and rescaling."""

from dataclasses import replace
import pytest
import tvm
from tvm import meta_schedule as ms, tir
from tvm.flex.dispatch import compiler as fc
from crt_fixtures import code, compiled, esp_assembly
from test_crt_qacc import menu_for, option, extract
from test_crt_qnn import choose, conv


def layer(tmp_path, launch=2, *, vector=True, zero=127):
    mod, x, y = conv(16, 3, 1, (1, 1, 0, 2), zero, point=19, n=24)
    menu = menu_for(mod, qacc_reduction="initialize")
    impl = option(menu, "positions", launch)
    spec = replace(impl.crt, pack_input="pie_zip", requantize="pie_vector" if vector else "hoisted")
    ex = extract(tmp_path, mod, menu, [replace(impl, crt=spec)])
    task, mapping = choose(ex)
    return ex, task, mapping, x, y


@pytest.mark.parametrize("launch", [0, 2])
def test_native_crt_space(tmp_path, launch):
    ex, task, mapping, x, y = layer(tmp_path, launch)
    space = fc.crt_space(ex, task.id, "call0", factors=(1, 2, 4))
    assert isinstance(space.context, ms.TuneContext)
    payload = space.context.mod["main"].body.block.body
    assert payload.attr_key == "pragma_import_c" and "esp.zero.qacc" in payload.value.value
    before = tvm.ir.save_json(space.context.mod)
    candidates = space.candidates()
    assert tvm.ir.structural_equal(space.context.mod, tvm.ir.load_json(before))
    assert [c.factor for c in candidates] == [1, 2, 4]
    assert len({c.key for c in candidates}) == 3
    assert len({c.program for c in candidates}) == 3
    (tmp_path / "db").mkdir()
    path = str(tmp_path / "db")
    db = ms.database.JSONDatabase(work_dir=path)
    for c in candidates:
        replay = tir.Schedule(space.context.mod)
        c.trace.apply_to_schedule(replay, remove_postproc=False)
        tvm.ir.assert_structural_equal(replay.mod, c.mod)
        kinds = [i.kind.name for i in c.trace.insts]
        assert ("Unroll" in kinds) == (c.factor > 1)
        assert ("Parallel" in kinds) == bool(launch)
        assert ("Split" in kinds) == (c.factor > 1)
        assert tvm.ir.structural_equal(space.context.mod, tvm.ir.load_json(before))
        mod = fc.build_crt_candidate(ex, mapping, schedules={"call0": c})
        (inv,) = mod.flex_manifest.invocations
        assert inv.candidate == c.key
        assert "esp.vmulas.s8.qacc" in code(tmp_path, mod)
        compiled(tmp_path, mod, x, y, launch)
        space.commit(db, c, [1e-3 / c.factor] * 3)
    del db
    db = ms.database.JSONDatabase(work_dir=path)
    best = space.best(db)
    assert best.key == candidates[-1].key and len(db) == 3
    again = fc.build_crt_candidate(ex, mapping, schedules={"call0": best})
    compiled(tmp_path, again, x, y, launch)
    assert "esp.vsat.s32" in esp_assembly(tmp_path, again)


def test_wrong_crt_history(tmp_path):
    ex, t, mapping, _, _ = layer(tmp_path)
    space = fc.crt_space(ex, t.id, "call0", factors=(1, 2))
    a, b = space.candidates()
    db = ms.database.MemoryDatabase()
    for bad in ([], [-1], [0.001, float("nan")]):
        with pytest.raises(ValueError):
            space.commit(db, a, bad)
    assert len(db) == 0
    for bad in (replace(a, trace=b.trace), replace(a, mod=b.mod), replace(a, factor=2)):
        with pytest.raises(ValueError):
            fc.build_crt_candidate(ex, mapping, schedules={"call0": bad})
    with pytest.raises(ValueError):
        fc.build_crt_candidate(ex, mapping, schedules={})
    with pytest.raises(ValueError):
        fc.build_crt_candidate(ex, mapping, schedules={"call0": a, "call1": a})
    space.commit(db, a, [0.001])
    for kw in (dict(launch=0), dict(vector=False), dict(zero=33)):
        other, task, other_mapping, _, _ = layer(tmp_path, **kw)
        alt = fc.crt_space(other, task.id, "call0")
        with pytest.raises(ValueError):
            alt.best(db)
        with pytest.raises(ValueError):
            fc.build_crt_candidate(other, other_mapping, schedules={"call0": a})
    for factors in ([5], [0], [1, 1], [], [True], [7]):
        with pytest.raises(ValueError):
            fc.crt_space(ex, t.id, "call0", factors=factors)


def test_validate_scheduled_package(tmp_path):
    from tvm.flex.dispatch import validation as v

    ex, task, mapping, x, y = layer(tmp_path)
    point = fc.crt_space(ex, task.id, "call0", factors=(8,)).candidates()[0]
    archive = tmp_path / "checked.tar"
    result = v.verify_crt_candidate(
        ex, mapping, v.Case((x,), (y,)), schedules={"call0": point}, mlf=archive
    )
    assert result.launches == (2,) and archive.is_file()
    assert result.manifest.invocations[0].candidate == point.key


def test_xacc_dense_schedule_and_stale_record(tmp_path):
    from test_crt_qnn import crt, graph, dense_chain

    mod, x, expected = dense_chain()
    ex = graph(tmp_path, mod, crt())
    task, mapping = choose(ex)
    sp = fc.crt_space(ex, task.id, "call0", factors=(1,))
    (candidate,) = sp.candidates()
    factory = fc.build_crt_candidate(ex, mapping, schedules={"call0": candidate})
    compiled(tmp_path, factory, x, expected, 2)
    db = ms.database.MemoryDatabase()
    wrong = ms.database.TuningRecord(
        candidate.trace, db.commit_workload(sp.context.mod), [0.001], sp.context.target, []
    )
    db.commit_tuning_record(wrong)
    with pytest.raises(ValueError, match="unmatched"):
        sp.best(db)


def test_policy_can_select_any_exact_oc_factor(tmp_path):
    ex, t, mapping, x, y = layer(tmp_path)
    (point,) = fc.crt_space(ex, t.id, "call0", factors=(3,)).candidates()
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping, schedules={"call0": point}), x, y, 2)
