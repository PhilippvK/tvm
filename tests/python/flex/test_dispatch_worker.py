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

"""Persist the native JSON database separately and replay the exact selected artifact."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.contrib import graph_executor

from compiler_fixtures import CPU, extract, fc, get_task, native, pair_dense


def _restore(folder, kind):
    selection = fc.Selection.from_json((folder / "plan.json").read_text())
    ex = extract(pair_dense(), target=CPU.replace("llvm", kind))
    assert selection.result.study == ex.study
    # Native JSONDatabase replays *all* traces on open. The raw path must
    # instead ignore the unrelated unknown intrinsic and restore the chosen one.
    assert fc.select(ex, selection.observations, database=folder) == selection
    factory = fc.build(ex, selection, database=folder)
    graph = json.loads(factory.get_graph_json())
    a, b, c = [i for i, _, _ in graph["heads"]]
    assert a == c and a != b
    if kind == "c":
        lib = str(folder / "replay.so")
        factory.export_library(lib, cc="gcc")
        factory = tvm.runtime.load_module(lib)
    rt = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    x = np.arange(24, dtype="int8").reshape(3, 8) - 7
    w = np.arange(32, dtype="int32").reshape(4, 8)
    rt.run(x=x)
    for i in range(3):
        np.testing.assert_array_equal(rt.get_output(i).numpy(), x.astype("int32") @ (w + (i % 2)).T)
    print("verified independent", kind)


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_restart_in_fresh_process(tmp_path, kind):
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    ex = extract(pair_dense(), target=CPU.replace("llvm", kind))
    scalar = get_task(ex, "call0.scalar")
    packed = get_task(ex, "call1.i8_multi4")
    obs = [
        native(db, ex, scalar, 0.125, target="llvm"),
        native(db, ex, scalar, 2, unroll=True),
        native(db, ex, packed, 3, trace=fc.kernel_trace(ex, packed.id)),
    ]
    plan = fc.select(ex, obs, database=db)
    assert plan.result.estimate.total_us == pytest.approx(5)
    assert "native_target" in plan.errors[obs[0].id]
    (tmp_path / "plan.json").write_text(plan.to_json())
    records = tmp_path / "database_tuning_record.json"
    orphan = json.loads(records.read_text().splitlines()[-1])
    tensorize = next(inst for inst in orphan[1][0][0] if inst[0] == "Tensorize")
    tensorize[2][0] = "unknown_unrelated_tile"
    with records.open("a") as out:
        out.write(json.dumps(orphan) + "\n")
    before = {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    assert len(before) == 3
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path), kind],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert "verified independent " + kind in proc.stdout
    assert {p: p.read_bytes() for p in tmp_path.glob("*.json")} == before


if __name__ == "__main__":
    _restore(Path(sys.argv[1]), sys.argv[2])
