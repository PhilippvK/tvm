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

"""Frozen catalogs and untrusted, unrelated records in an independent worker."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, tir
from tvm.contrib import graph_executor
from tvm.flex.dispatch import space

from compiler_fixtures import extract, fc, get_task, one_dense
from space_fixtures import choose, observation, option_target


def _restore(folder, kind):
    frozen = json.loads((folder / "contracts.json").read_text())
    manifest = space.Manifest.from_json(frozen["manifest"])
    selection = fc.Selection.from_json(frozen["selection"])
    baseline = extract(one_dense(), target=frozen["target"])
    ex = space.prepare(baseline, manifest.config, seed=manifest.seed)
    assert ex.generation == manifest and ex.study == selection.result.study
    choice = frozen["choice"]
    unused = frozen["unused"]
    assert all(tir.TensorIntrin.get(name, allow_missing=True) is None for name in (choice, unused))

    def resolve(_):
        return fc.select(ex, selection.observations, database=folder)

    # Every reader sees the same frozen profile, even on concurrent first use.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for replayed in pool.map(resolve, range(3)):
            assert replayed.errors == selection.errors
            assert replayed == selection
    assert tir.TensorIntrin.get(unused, allow_missing=True) is None
    registered = tir.TensorIntrin.get(choice)
    factory = fc.build(ex, selection, database=folder)
    if kind == "c":
        lib = str(folder / "replay.so")
        factory.export_library(lib, cc="gcc")
        factory = tvm.runtime.load_module(lib)
    graph = graph_executor.GraphModule(factory["default"](tvm.cpu()))
    data = np.arange(24, dtype="int8").reshape(3, 8) - 13
    graph.run(x=data)
    np.testing.assert_array_equal(
        graph.get_output(0).numpy(),
        data.astype("int32") @ np.arange(32, dtype="int32").reshape(4, 8).T,
    )
    # A name collision is local to this process. Do not repair or overwrite it.
    tir.TensorIntrin.register(choice, registered.desc, registered.desc, override=True)
    again = resolve(None)
    assert set(again.errors) == {o.id for o in selection.observations}
    assert tvm.ir.structural_equal(tir.TensorIntrin.get(choice).impl, registered.desc)
    with pytest.raises(ValueError):
        fc.build(ex, selection, database=folder)
    assert tir.TensorIntrin.get(unused, allow_missing=True) is None
    print("verified independent", kind)


def _intrinsic(candidate):
    return next(i[2][0] for i in candidate.trace.as_json()[0] if i[0] == "Tensorize")


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_worker_restores_only_the_accepted_option(tmp_path, kind):
    sources = tmp_path / "local"
    target = option_target(sources, kind)
    study = space.create(extract(one_dense(), target=target), seed=43)
    ex = study.extraction
    a, b = [get_task(ex, "call0." + name) for name in ("i8_multi4", "unrolled")]
    ctx = study.for_task(b.id)
    first, second = [choose(ctx, task.id) for task in (a, b)]
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    good = observation(db, study, second, 7)
    # The faster row belongs to another branch. It must not trigger registration.
    wrong = observation(db, study, first, 1, task=b.id)
    selection = fc.select(ex, [good, wrong], database=db)
    assert selection.errors == {wrong.id: ("generator_branch",)}
    assert selection.assignments["call0"].record == good.id
    records = tmp_path / "database_tuning_record.json"
    orphan = json.loads(records.read_text().splitlines()[-1])
    tensorize = next(inst for inst in orphan[1][0][0] if inst[0] == "Tensorize")
    tensorize[2][0] = "unknown_unrelated_tile"
    with records.open("a") as out:
        out.write(json.dumps(orphan) + "\n")
    (tmp_path / "contracts.json").write_text(
        json.dumps(
            {
                "target": str(ex.target),
                "manifest": study.manifest.to_json(),
                "selection": selection.to_json(),
                "choice": _intrinsic(second),
                "unused": _intrinsic(first),
            }
        )
    )
    sources.rename(tmp_path / "moved")
    files = {p: p.read_bytes() for p in tmp_path.glob("*.json")}
    assert len(files) == 3
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path), kind],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1600:]
    assert "verified independent " + kind in proc.stdout
    assert files == {p: p.read_bytes() for p in tmp_path.glob("*.json")}


if __name__ == "__main__":
    _restore(Path(sys.argv[1]), sys.argv[2])
