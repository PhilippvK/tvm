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

"""End-to-end FLEX MetaSchedule database commands on small CPU modules."""

import json
from pathlib import Path
import subprocess
import sys
import pytest
import tvm
from tvm import meta_schedule as ms, te, tir
from tvm.driver.flex.main import main


def module(n):
    x = te.placeholder((n,), dtype="float32", name="x")
    return tvm.IRModule(
        {"main": te.create_prim_func([x, te.compute((n,), lambda i: x[i] + 1, name="y")])}
    )


def create(path, specs):
    path.mkdir()
    db = ms.database.JSONDatabase(work_dir=str(path))
    for n, kind, latency in specs:
        mod = module(n)
        sch = tir.Schedule(mod)
        if n == 8:
            sch.get_block("root")
        sch.enter_postproc()
        target = tvm.target.Target(kind) if kind else None
        db.commit_tuning_record(
            ms.database.TuningRecord(
                sch.trace,
                db.commit_workload(mod),
                [latency] if latency is not None else None,
                target,
                None,
                100.5,
                n,
            )
        )
    return path


@pytest.fixture
def database(tmp_path):
    return create(
        tmp_path / "db",
        [
            (8, "llvm", 0.5),
            (8, "llvm", 0.5),
            (8, "llvm", 0.25),
            (8, "c", 0.125),
            (16, "llvm", 0.75),
            (16, "llvm", 1e10),
            (16, None, None),
        ],
    )


def read(path):
    return ms.database.JSONDatabase(
        work_dir=str(path), allow_missing=False
    ).get_all_tuning_records()


def run(capsys, *args, code=0):
    status = main(["db", *map(str, args)])
    out, err = capsys.readouterr()
    assert status == code, (out, err)
    if code:
        assert "Traceback" not in err
        return err
    return json.loads(out)


def snapshot(path):
    return {f.relative_to(path): f.read_bytes() for f in path.rglob("*") if f.is_file()}


def test_help_is_lazy():
    code = """
import sys
from tvm.driver.flex.main import main
for command in ([],["view"],["analyze-traces"],["filter"],["prune"],["merge"]):
    assert main(["db", *command, "--help"]) == 0
for mod in ("tvm.driver.tvmc", "tvm.tir.tensor_intrin","tvm.meta_schedule.database.db_utils",
            "tvm.meta_schedule.database.analyze_traces", "ime", "boto3"):
    assert mod not in sys.modules,mod
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_reports(capsys, database):
    before = snapshot(database)
    for command in ["view", "analyze-traces"]:
        result = run(capsys, command, database, "--json")
        assert result == run(capsys, command, database, "--json")
        assert result["records"] == 7 and result["workloads"] == 2
        assert result["successful"] == 5
        if command == "analyze-traces":
            assert result["instructions"] == {"EnterPostproc": 7, "GetBlock": 4}
        else:
            assert result["duplicates"] == 1
    assert snapshot(database) == before


@pytest.mark.parametrize("name", ["filter", "merge", "prune"])
def test_writes(capsys, database, tmp_path, name):
    out = tmp_path / name
    before = snapshot(database)
    more = {"filter": ["--target-kind", "llvm", "--top-k", 1], "merge": [database], "prune": []}
    count = {"filter": 2, "merge": 14, "prune": 3}[name]
    stats = run(capsys, name, database, *more[name], "-o", out, "--json")
    assert stats["written"] == stats["retained"] == count
    assert stats["input"] == stats["rejected"] + count
    recs = read(out)
    assert len(recs) == count and all(float(r.timestamp) == 100.5 for r in recs)
    if name != "merge":
        expect = [("llvm", 8, 0.25), ("llvm", 16, 0.75)]
        if name == "prune":
            expect.insert(0, ("c", 8, 0.125))
        assert (
            sorted((r.target.kind.name, r.space_idx, float(r.run_secs[0])) for r in recs) == expect
        )
        for record in recs:
            tvm.ir.assert_structural_equal(
                record.as_measure_candidate().sch.mod, module(record.space_idx)
            )
    assert snapshot(database) == before
    saved = snapshot(out)
    assert "exist" in run(capsys, name, database, *more[name], "-o", out, code=4).lower()
    assert snapshot(out) == saved


def test_no_overwrites(capsys, tmp_path, database):
    original = snapshot(database)
    for out in (database, database / "database_workload.json", database / "new"):
        assert run(capsys, "filter", database, "-o", out, "--append", code=4)
    assert snapshot(database) == original
    unrelated = tmp_path / "other"
    unrelated.mkdir()
    (unrelated / "user.txt").write_text("keep")
    assert run(capsys, "prune", database, "-o", unrelated, code=4)
    assert snapshot(unrelated) == {Path("user.txt"): b"keep"}


def test_empty(capsys, tmp_path):
    empty = create(tmp_path / "empty", [])
    for action in ("view", "analyze-traces"):
        summary = run(capsys, action, empty, "--json")
        assert summary["records"] == summary["workloads"] == 0
    out = tmp_path / "pruned"
    assert run(capsys, "prune", empty, "-o", out, "--json")["written"] == 0
    assert len(read(out)) == 0


def test_unavailable_intrinsic(capsys, tmp_path):
    path = create(tmp_path / "external", [(8, "c", 0.5)])
    f = path / "database_tuning_record.json"
    rec = json.loads(f.read_text())
    rec[1][0][0].append(["Tensorize", ["b0"], ["missing_stage3_intrin", 1], []])
    f.write_text(json.dumps(rec) + "\n")
    before = snapshot(path)
    for action in ("view", "analyze-traces"):
        result = run(capsys, action, path, "--json")
        assert result["tensor_intrinsics"] == {"missing_stage3_intrin": 1}
    error = run(capsys, "analyze-traces", path, "--replay", code=4)
    assert "missing_stage3_intrin" in error and "record 1" in error
    assert snapshot(path) == before


def test_cli_selection_and_append(capsys, tmp_path, database):
    out = tmp_path / "chosen_workload.json"
    initial = run(
        capsys,
        "filter",
        database,
        "--target-kind",
        "c",
        "--timestamp-max",
        "101",
        "--drop-duplicates",
        "-o",
        out,
        "--json",
    )
    assert initial["written"] == 1
    assert (
        run(
            capsys,
            "merge",
            database,
            database,
            "--limit",
            "1",
            "--append",
            "--ordered",
            "-o",
            out,
            "--json",
        )["written"]
        == 1
    )
    summary = run(capsys, "view", out, "--json")
    assert summary["records"] == 2
    assert len(summary["groups"]) == 2 and summary["workloads"] == 1
    assert run(capsys, "view", out, "--limit", "1", "--json")["records"] == 1
    archive = tmp_path / "new.tar.xz"
    assert run(capsys, "prune", out, "-o", archive, "--json")["written"] == 2
    assert run(capsys, "analyze-traces", archive, "--json", "--replay")["replayed"] == 2
    assert "append" in run(capsys, "filter", out, "-o", archive, "--append", code=4)


def test_reports_do_not_clobber_files(capsys, tmp_path, database):
    before = snapshot(database)
    for action, flag, path in [
        ("view", "--export", database / "report.csv"),
        ("view", "--export", database / "database_tuning_record.json"),
        ("analyze-traces", "--dump", database / "logs"),
    ]:
        assert run(capsys, action, database, flag, path, code=4)
    assert snapshot(database) == before
    dest = tmp_path / "summary.csv"
    summary = run(capsys, "view", database, "--tensorization-details", "--export", dest, "--json")
    assert len(summary["tensorization"]["records"]) == 7
    assert "row_type" in dest.read_text()
    assert run(capsys, "view", database, "--export", dest, code=4)
    malformed = tmp_path / "weights.json"
    malformed.write_text("[]")
    assert "weights" in run(capsys, "view", database, "--workload-weights", malformed, code=4)


def test_cli_errors_and_empty_policy(capsys, tmp_path, database):
    empty = create(tmp_path / "empty", [])
    assert run(capsys, "view", empty, "--require-records", code=4)
    assert "required" in run(capsys, "filter", database, code=2)
    assert run(capsys, "filter", database, "--top-k", "0", "-o", tmp_path / "bad", code=2)
    assert run(capsys, "prune", database, "--replay", "-o", tmp_path / "bad", code=2)
    assert run(capsys, "analyze-traces", database, "--limit", "-1", code=4)
    assert run(capsys, "view", "s3://unused", code=4)
    assert run(capsys, "view", tmp_path / "missing", code=4)
    damaged = tmp_path / "bad.tar"
    damaged.write_bytes(b"invalid")
    assert run(capsys, "view", damaged, code=4)
    assert not (tmp_path / "bad").exists()


def test_reports_avoid_registration(database):
    code = """
import sys
from tvm.driver.flex.main import main
for command in ("view","analyze-traces"):
    assert main(["db", command, sys.argv[1],"--json"])==0
assert "tvm.tir.tensor_intrin" not in sys.modules
assert "tvm.driver.tvmc" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(database)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("filename", ["missing", "partial_workload.json", "bad.tar"])
def test_driver_database_errors(filename, tmp_path, capsys):
    from tvm import relay

    x = relay.var("x", shape=(8,), dtype="float32")
    mod = tvm.IRModule.from_expr(relay.Function([x], relay.add(x, x)))
    model = tmp_path / "model.relay"
    model.write_text(mod.astext(show_meta_data=True))
    bad = tmp_path / filename
    if filename != "missing":
        bad.touch()
    output = tmp_path / "unused.tar"
    assert (
        main(
            [
                "compile",
                "--target",
                "llvm",
                "--input-shapes",
                "x:[8]",
                "--ms-db",
                str(bad),
                "-o",
                str(output),
                str(model),
            ]
        )
        == 4
    )
    error = capsys.readouterr().err
    assert "MetaSchedule database" in error and str(bad) in error and "Traceback" not in error
    assert not output.exists()


@pytest.mark.parametrize("bad", ["nan", "-inf"])
def test_reject_invalid_bounds(capsys, tmp_path, database, bad):
    assert run(capsys, "filter", database, "--timestamp-max=" + bad, "-o", tmp_path / "out", code=4)
    assert not (tmp_path / "out").exists()
