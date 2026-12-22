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

"""Local MetaSchedule database inputs, limits, and outputs."""

import io
import tarfile
import pytest
import tvm
from tvm import meta_schedule as ms, te, tir
from tvm.meta_schedule.database import db_utils as dbu


def module(n):
    a = te.placeholder((n,), dtype="float32", name="a")
    b = te.compute((n,), lambda i: a[i] + 1, name="b")
    return tvm.IRModule({"main": te.create_prim_func([a, b])})


def populate(path, prefix="database"):
    path.mkdir(parents=True, exist_ok=True)
    inputs = path / f"{prefix}_workload.json", path / f"{prefix}_tuning_record.json"
    db = ms.database.JSONDatabase(*map(str, inputs))
    workloads = [db.commit_workload(module(n)) for n in (8, 16)]
    # The first measurement deliberately references the last workload.
    for i, workload in enumerate(reversed(workloads)):
        sch = tir.Schedule(workload.mod)
        sch.get_block("b")
        db.commit_tuning_record(
            ms.database.TuningRecord(
                sch.trace, workload, [0.25 + i], tvm.target.Target("llvm"), None, 42.5, i + 7
            )
        )
    return inputs


@pytest.mark.parametrize("where", ["dir", "workload", "record", "tar", "xz"])
def test_discovery_and_limit(tmp_path, where):
    source = tmp_path / "nested"
    paths = populate(source / "a" / "b", "my_workload_target")
    if where in ("tar", "xz"):
        location = tmp_path / ("input.tar" if where == "tar" else "input.tar.xz")
        with tarfile.open(location, "w" if where == "tar" else "w:xz") as archive:
            archive.add(source, arcname="run")
    else:
        location = {"dir": source, "record": paths[1], "workload": paths[0]}[where]
    snapshot = {p: p.read_bytes() for p in paths}
    db = dbu.load_ms_db_wrapper(str(location), module_equality="ignore-ndarray", limit=1)
    assert len(db) == 1
    (rec,) = db.get_all_tuning_records()
    tvm.ir.assert_structural_equal(rec.workload.mod, module(16))
    assert rec.space_idx == 7 and float(rec.timestamp) == 42.5
    assert len(db.get_top_k(db.commit_workload(module(16)), 1)) == 1
    if where in ("tar", "xz"):
        # A returned archive DB must survive the extraction directory.
        db.commit_workload(module(24))
    assert snapshot == {p: p.read_bytes() for p in paths}


def test_native_limit_retains_workloads(tmp_path):
    populate(tmp_path)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path), allow_missing=False, limit=1)
    assert len(db) == 1 and db.has_workload(module(16)) and db.has_workload(module(8))


def test_missing_empty_and_ambiguous(tmp_path):
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    with pytest.raises(ValueError, match="No .*pair"):
        dbu.load_ms_db_wrapper(db_dir)
    assert not list(db_dir.iterdir())
    first = db_dir / "x_workload.json"
    first.touch()
    with pytest.raises(ValueError, match="[Ii]ncomplete"):
        dbu.load_ms_db_wrapper(str(first))
    assert list(db_dir.iterdir()) == [first]
    (db_dir / "x_tuning_record.json").touch()
    assert len(dbu.load_ms_db_wrapper(db_dir)) == 0
    populate(db_dir / "nested")
    with pytest.raises(ValueError, match="[Aa]mbiguous"):
        dbu.load_ms_db_wrapper(db_dir)
    assert len(dbu.load_ms_db_wrapper(first)) == 0
    with pytest.raises(ValueError, match="limit"):
        dbu.load_ms_db_wrapper(first, limit=-1)


@pytest.mark.parametrize("other", ["empty", "duplicate", "../outside", "link"])
def test_bad_archive(tmp_path, other):
    path = tmp_path / "input.tar"
    with tarfile.open(path, "w") as archive:
        if other == "duplicate":
            for folder in ("a", "b"):
                archive.add(populate(tmp_path / folder)[0].parent, arcname=folder)
        elif other != "empty":
            info = tarfile.TarInfo(other)
            if other == "link":
                info.type = tarfile.SYMTYPE
                info.linkname = "../outside"
            archive.addfile(info, io.BytesIO(b""))
    with pytest.raises(ValueError, match="([Aa]mbiguous|[Uu]nsafe|No .*pair)"):
        dbu.load_ms_db_wrapper(path)
    assert not (tmp_path / "outside").exists()


def test_json_copy_binds_destination(tmp_path):
    populate(tmp_path)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    destination = ms.database.MemoryDatabase()
    dbu.db_to_json_db(db, destination)
    for rec in destination.get_all_tuning_records():
        assert destination.commit_workload(rec.workload.mod).same_as(rec.workload)
        assert rec.space_idx in (7, 8)
    with pytest.raises(ValueError, match="append"):
        dbu.db_to_json_db(db, destination)
    dbu.db_to_json_db(db, destination, append=True)
    assert len(destination) == 4
