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

"""Database utilities operate on metadata without re-running schedules."""

import json
import pytest
import tvm
from tvm import meta_schedule as ms, te, tir
from tvm.meta_schedule.database import db_utils as dbu


def source(directory, kind="llvm", times=(0.3, 0.2), n=4):
    directory.mkdir()
    x = te.placeholder((n,), dtype="float32", name="x")
    y = te.compute((n,), lambda i: x[i] * 2, name="y")
    mod = tvm.IRModule({"main": te.create_prim_func([x, y])})
    db = ms.database.JSONDatabase(work_dir=str(directory))
    w = db.commit_workload(mod)
    for i, secs in enumerate(times):
        sch = tir.Schedule(mod)
        sch.get_block("root")
        sch.enter_postproc()
        db.commit_tuning_record(
            ms.database.TuningRecord(
                sch.trace,
                w,
                [secs] if secs is not None else None,
                tvm.target.Target(kind),
                None,
                100.5 + i,
                3,
            )
        )
    return directory


@pytest.mark.parametrize(
    "filename", ["out", "p_workload.json", "p_tuning_record.json", "records.tar", "test.tar.xz"]
)
def test_export_and_reload(tmp_path, filename):
    from tvm.meta_schedule.database.records import read_records, write_records

    path = source(tmp_path / "db")
    dest = tmp_path / filename
    records = read_records(path)
    assert len(records) == 2 and [r.mean for r in records] == [0.3, 0.2]
    write_records(records, dest, inputs=[path])
    native = dbu.load_ms_db_wrapper(dest)
    assert len(native) == 2
    for rec in native.get_all_tuning_records():
        assert rec.space_idx == 3
        assert float(rec.timestamp) in [100.5, 101.5]
        tvm.ir.assert_structural_equal(rec.as_measure_candidate().sch.mod, records[0].workload.mod)
    assert [r.payload for r in read_records(dest)] == [r.payload for r in records]
    with pytest.raises(ValueError, match="exists"):
        write_records(records, dest, inputs=[path])
    if filename.endswith((".tar", ".xz")):
        with pytest.raises(ValueError, match="append"):
            write_records(records, dest, inputs=[path], append=True)
    else:
        write_records(records, dest, inputs=[path], append=True)
        assert len(dbu.load_ms_db_wrapper(dest)) == 4
        assert len(set(r.workload for r in read_records(dest))) == 1


@pytest.mark.parametrize(
    "bad", ["not JSON", "{}", "[19, []]", "[-1, []]", "[0, [[], null, null, null]]"]
)
def test_bad_row_and_limit(tmp_path, bad):
    from tvm.meta_schedule.database.records import read_records

    db = source(tmp_path / "db", times=(0.5,))
    with (db / "database_tuning_record.json").open("a") as f:
        f.write(bad + "\n")
    assert len(read_records(db, limit=1)) == 1
    with pytest.raises(ValueError, match="record 2"):
        read_records(db)


def test_append_new_workload_and_failed_append(tmp_path):
    from tvm.meta_schedule.database.records import read_records, write_records

    a = source(tmp_path / "a", n=8)
    b = source(tmp_path / "b", n=16)
    records = read_records(b)
    write_records(records, a, inputs=[b], append=True)
    assert len(dbu.load_ms_db_wrapper(a)) == 4
    loaded = read_records(a)
    assert len(set(r.workload for r in loaded)) == 2
    original = {p: p.read_bytes() for p in a.iterdir()}
    with pytest.raises(ValueError, match="input"):
        write_records(records, a / "database_tuning_record.json", inputs=[a], append=True)
    assert original == {p: p.read_bytes() for p in a.iterdir()}


def test_missing_tensor_intrin(tmp_path):
    from tvm.meta_schedule.database.records import read_records

    db = source(tmp_path / "source", times=(0.5,))
    p = db / "database_tuning_record.json"
    rec = json.loads(p.read_text())
    rec[1][0][0].append(["Tensorize", ["b0"], ["stage3_absent_intrin", 1], []])
    p.write_text(json.dumps(rec) + "\n")
    (item,) = read_records(db)
    assert item.intrinsics == ["stage3_absent_intrin"]
    with pytest.raises(ValueError, match="record 1.*stage3_absent_intrin"):
        item.replay()


def test_reload_diagnoses_unknown_intrinsic(tmp_path):
    db = source(tmp_path / "db", times=(0.5,))
    path = db / "database_tuning_record.json"
    rec = json.loads(path.read_text())
    rec[1][0][0].append(["Tensorize", ["b0"], ["stage3_absent_intrin", 1], []])
    path.write_text(json.dumps(rec) + "\n")
    with pytest.raises(
        (ValueError, tvm.error.TVMError), match="stage3_absent_intrin.*not registered"
    ):
        ms.database.JSONDatabase(work_dir=str(db), allow_missing=False)
    with pytest.raises(ValueError, match="record 1.*stage3_absent_intrin"):
        dbu.load_ms_db_wrapper(db)


def test_failed_second_table_rollback(tmp_path, monkeypatch):
    from pathlib import Path
    from tvm.meta_schedule.database.records import read_records, write_records

    db = source(tmp_path / "db", n=8)
    dest = source(tmp_path / "dest")
    before = {p: p.read_bytes() for p in dest.iterdir()}
    real_replace = Path.replace

    def fail_last(path, other):
        if other == dest / "database_tuning_record.json":
            raise OSError("test interruption")
        return real_replace(path, other)

    monkeypatch.setattr(Path, "replace", fail_last)
    with pytest.raises(OSError, match="interruption"):
        write_records(read_records(db), dest, inputs=[db], append=True)
    assert before == {p: p.read_bytes() for p in dest.iterdir()}


def test_incomplete_and_malformed_outputs_are_untouched(tmp_path):
    from tvm.meta_schedule.database.records import read_records, write_records

    db = source(tmp_path / "db", n=8)
    dest = tmp_path / "existing_workload.json"
    dest.touch()
    records = read_records(db)
    with pytest.raises(ValueError, match="incomplete"):
        write_records(records, dest, inputs=[db], append=True)
    other = tmp_path / "existing_tuning_record.json"
    other.write_text("invalid")
    with pytest.raises(ValueError, match="record 1"):
        write_records(records, dest, inputs=[db], append=True)
    assert not dest.read_bytes() and other.read_text() == "invalid"
