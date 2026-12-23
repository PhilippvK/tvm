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

"""Exercise the fixed TE schedule on complete tiles and on split reductions."""

from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import te
from tvm.flex.intrin import Catalog, Codegen, builtin_catalog
from tvm.flex.intrin.artifact import artifact
from tvm.flex.target import resolve, load_profile
from tvm.flex.target.catalog import CatalogProfile
from tvm.topi.flex_cpu.tensorize import packed_dense, schedule_packed_dense

HOST = "-device=flex_cpu -profile=host_scalar -intrinsics=portable_dotp,portable_multi_dotp"


def build(target, entry_id, tiles=3, rows=2, copies=1):
    state = resolve(target)
    entry = state.profile.catalog.get(entry_id)
    op = entry.instruction.op
    a = te.placeholder((rows, tiles * op.k), op.lhs, "a")
    b = te.placeholder((2, tiles, op.n, op.k), op.rhs, "b")
    results = [packed_dense(a, b, state, entry_id) for _ in range(copies)]
    schedule = schedule_packed_dense(results, state)
    inputs = [a, b, *results]
    imported = artifact(state, entry_id)
    tir = tvm.lower(schedule, inputs)
    assert "pragma_" + imported.pragma in tir.script()
    assert imported.symbol in tir.script()
    return tvm.build(schedule, inputs, target=target, name="run_dense"), imported


def run(target, entry_id, tmp_path, tiles=3, rows=2, copies=1):
    kernel = resolve(target).profile.catalog.get(entry_id)
    op = kernel.instruction.op
    func, imported = build(target, entry_id, tiles, rows, copies)
    if target.kind.name == "c":
        code = func.get_source()
        assert imported.source.strip() in code
        path = str(tmp_path / "run_dense.so")
        func.export_library(path, cc="gcc")
        func = tvm.runtime.load_module(path)
    else:
        code = func.get_source("ll")
    rng = np.random.default_rng(42)
    a = rng.integers(-128, 128, size=(rows, tiles * op.k)).astype(op.lhs)
    b = rng.integers(-128, 128, size=(2 * op.n, tiles * op.k)).astype(op.rhs)
    w = b.reshape(2, op.n, tiles, op.k).transpose(0, 2, 1, 3).copy()
    outputs = [
        tvm.nd.array(np.full((rows, 2 * op.n), 13, dtype=op.accumulator)) for _ in range(copies)
    ]
    func["run_dense"](tvm.nd.array(a), tvm.nd.array(w), *outputs)
    ref = a.astype(op.accumulator) @ b.astype(op.accumulator).T
    for result in outputs:
        np.testing.assert_array_equal(result.numpy(), ref)
    return code, imported


@pytest.mark.parametrize("backend", ["c", "llvm"])
@pytest.mark.parametrize("entry", ["i8_dot4", "i8_multi4", "f32_dot4"])
@pytest.mark.parametrize("tiles,rows", [(1, 1), (3, 2)])
def test_schedule(backend, entry, tiles, rows, tmp_path):
    run(tvm.target.Target(backend + " " + HOST), entry, tmp_path, tiles, rows)


@pytest.mark.parametrize("backend", ["c", "llvm"])
@pytest.mark.parametrize("mode", ["always", "never"])
def test_repeat_and_inline(backend, mode, tmp_path):
    kernel = builtin_catalog().get("i8_multi4")
    swapped = replace(kernel.abi, order=("acc", "b", "a"))
    custom = replace(kernel, abi=swapped, options=Codegen(inline=mode))
    contents = load_profile("host_scalar").to_dict()
    contents.update(version=2, catalog=Catalog((custom,)))
    path = tmp_path / "schedule.json"
    path.write_text(CatalogProfile(**contents).to_json())
    target = tvm.target.Target(
        f"{backend} -device=flex_cpu -profile={path} -intrinsics={custom.family}"
    )
    code, imported = run(target, custom.id, tmp_path, copies=2)
    if backend == "llvm":
        assert ("@" + imported.symbol + "(" in code) == (mode == "never")
    else:
        assert ("noinline" if mode == "never" else "always_inline") in code


def test_metadata_without_compilation(monkeypatch):
    state = resolve("llvm " + HOST)
    a = te.placeholder((3, 8), "int8", "data")
    b = te.placeholder((2, 2, 4, 4), "int8", "packed")
    monkeypatch.setenv("PATH", "")
    out = packed_dense(a, b, state, "i8_multi4")
    raw = te.create_prim_func([a, b, out]).script()
    for token in ("flex.kernel_id", "i8_multi4", "flex.family", "flex.instruction", "flex.options"):
        assert token in raw
    assert "pragma_import" not in raw
    with pytest.raises(ValueError, match="missing compiler"):
        schedule_packed_dense([out], state)
    with pytest.raises(ValueError, match="dtype"):
        packed_dense(a, b, state, "i8_dot4")
