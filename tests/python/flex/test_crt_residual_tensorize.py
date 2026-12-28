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

"""Native add traces and replay of the actual fused TIR through Relay AOT."""

from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, tir
from tvm.flex.dispatch import compiler as fc
from tvm.flex.intrin import Requirements

from crt_fixtures import code, compiled
from test_crt_residual_space import graph, KERNEL


def example(entry, params):
    # The fixture has unit and half-unit slopes. This provider supports no others.
    assert params.zero_points == (-5, 4, -8)
    assert params.multipliers == (1 << 30,) * 3
    assert params.shifts == (0, -1, -18)
    assert params.clip == (-104, 100)
    return f"""
    for (int i=0; i<{entry.lanes}; ++i) {{
        int t = (lhs[i] + 5) * 2 + rhs[i] - 4;
        int y = (t + (t > 0) - (t < 0)) / 2 - 8;
        out[i] = y > 100 ? 100 : y < -104 ? -104 : y;
    }}"""


PROVIDERS = {KERNEL.provider: example}


def space(ex, paths, providers=PROVIDERS):
    return fc.crt_residual_space(ex, paths["call0"], "call0", providers=providers)


def factory(ex, paths, point, providers=PROVIDERS):
    return fc.build_crt_candidate(
        ex, paths, schedules={"call0": point}, residual_providers=providers
    )


@pytest.mark.parametrize("launch", [0, 2])
def test_native_tensorize_and_c_output(tmp_path, launch):
    ex, paths = graph(tmp_path, launch=launch)
    ctx = space(ex, paths)
    assert isinstance(ctx.context, ms.TuneContext)
    trivial, point = ctx.candidates()
    assert trivial.kernel is None and point.kernel == KERNEL
    assert "Tensorize" in str(point.trace.as_json())
    assert "Tensorize" not in str(trivial.trace.as_json())
    assert ("Parallel" in str(point.trace.as_json())) == bool(launch)
    assert tir.TensorIntrin.get(point.intrin) is not None
    db = ms.database.JSONDatabase(work_dir=str(tmp_path), allow_missing=True)
    # Synthetic seconds exercise database mechanics only.
    ctx.commit(db, trivial, [0.009])
    ctx.commit(db, point, [0.003, 0.008, 0.001])
    ex, paths = graph(tmp_path, launch=launch)
    reopened = ms.database.JSONDatabase(work_dir=str(tmp_path), allow_missing=False)
    winner = space(ex, paths).best(reopened)
    assert winner.key == point.key and winner.trace.as_json() == point.trace.as_json()
    result = factory(ex, paths, winner)
    assert result.flex_manifest.invocations[0].candidate == point.key
    src = code(tmp_path, result)
    assert "flex_add_" in src and "TVMBackendAllocWorkspace" not in src
    assert "flex_add_" not in code(tmp_path, factory(ex, paths, trivial))
    a = np.array(
        [-128, -111, -3, -5, -4, -5, -3, -5, -6, -6, -6, 50, 80, 110, 127], "int8"
    ).reshape(1, 3, 5)
    b = np.array([-128, -7, -1, 1, 1, 3, 1, 5, 6, 7, 9, 23, 100, 100, 127], "int8").reshape(a.shape)
    t = 2 * (a.astype("int32") + 5) + b.astype("int32") - 4
    expected = (np.sign(t) * ((np.abs(t) + 1) // 2) - 8).clip(-104, 100).astype("int8")
    compiled(tmp_path, result, (a, b), expected, launch)


def test_no_provider_or_wrong_tile_falls_back_without_registration(tmp_path):
    ex, paths = graph(tmp_path)
    for providers in ({}, {KERNEL.provider: lambda *_: None}):
        (scalar,) = space(ex, paths, providers).candidates()
        assert scalar.kernel is None
        assert "flex_add_" not in code(tmp_path, factory(ex, paths, scalar, providers))

    def fail(*_):
        raise AssertionError("an incompatible kernel must never be materialized")

    for entry in (
        replace(KERNEL, lanes=4),
        replace(KERNEL, requirements=Requirements(alignment=2)),
    ):
        ex, paths = graph(tmp_path, (entry,))
        (scalar,) = space(ex, paths, {entry.provider: fail}).candidates()
        assert scalar.kernel is None


def test_bind_to_actual_tir_provider_and_placement(tmp_path):
    ex, paths = graph(tmp_path)
    ctx = space(ex, paths)
    scalar, point = ctx.candidates()
    for bad in (
        replace(point, key="bad"),
        replace(point, program=scalar.program),
        replace(point, trace=scalar.trace),
        replace(point, mod=scalar.mod),
        replace(point, intrin=None),
        replace(point, kernel=None),
    ):
        with pytest.raises(ValueError):
            factory(ex, paths, bad)
    for providers in ({}, {KERNEL.provider: lambda *a: example(*a) + "\n/* different */"}):
        with pytest.raises(ValueError):
            factory(ex, paths, point, providers)
    other, picks = graph(tmp_path, launch=2)
    with pytest.raises(ValueError):
        factory(other, picks, point)
    with pytest.raises(ValueError):
        fc.crt_residual_space(ex, paths["call0"], "call1", providers=PROVIDERS)
    with pytest.raises(ValueError):
        ctx.commit(ms.database.MemoryDatabase(), point, [float("nan")])


def test_catalog_is_lazy_and_program_identity_tracks_generator(tmp_path):
    """Two legal descriptions can share a tile width. An old database cannot cross a C edit."""
    other = replace(KERNEL, id="other_five", provider="other_body")
    calls = []

    def emit(entry, params):
        calls.append(entry.id)
        return example(entry, params) + f"\n/* {entry.id} */"

    ex, paths = graph(tmp_path, (KERNEL, other))
    assert not calls
    assert len(space(ex, paths, {}).candidates()) == 1 and not calls
    providers = {KERNEL.provider: emit, other.provider: emit}
    ctx = space(ex, paths, providers)
    assert sorted(calls) == sorted([KERNEL.id, other.id])
    scalar, a, b = ctx.candidates()
    assert a.intrin != b.intrin and a.kernel.lanes == b.kernel.lanes and len(calls) == 2
    assert ctx.arithmetic is not None
    original = ex.tasks[paths["call0"]].dispatched[0]
    from tvm.flex.dispatch.compiler.residual import lower

    task = next(t for t in ex.study.tasks if t.id == paths["call0"])
    fixed = lower(ex, task, original)
    stripped = scalar.mod["main"].without_attr("flex.crt_residual_contract")
    assert tvm.ir.structural_equal(fixed["main"], stripped)
    db = ms.database.MemoryDatabase()
    ctx.commit(db, a, [0.012])  # synthetic value for replay only
    assert space(ex, paths, providers).best(db).key == a.key
    providers[other.provider] = example
    assert space(ex, paths, providers).ranked(db) == ()


def test_refuse_malformed_providers_and_partial_maps(tmp_path):
    ex, paths = graph(tmp_path)
    for result in ("", None, 0, "void f()\0"):
        providers = {KERNEL.provider: lambda *args: result}
        if result is None:
            assert len(space(ex, paths, providers).candidates()) == 1
        else:
            with pytest.raises(ValueError, match="provider body"):
                space(ex, paths, providers)
    with pytest.raises(ValueError, match="mapping"):
        space(ex, paths, ["bad"])
    with pytest.raises(ValueError, match="explicit schedule"):
        fc.build_crt_candidate(ex, paths, residual_providers=PROVIDERS)
    with pytest.raises(ValueError, match="schedule"):
        fc.build_crt_candidate(ex, paths, schedules={"call1": space(ex, paths).candidates()[0]})
