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

"""Opt-in X60 full-reduction kernels through the grouped FLEX compiler."""

from dataclasses import replace
import hashlib

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc, Resources
from leaf_fixtures import x60
from tvm.flex.intrin.catalog import builtin_catalog
from tvm.flex.intrin.match import implementation_checks
from tvm.flex.target import resolve
from tvm.flex.target.profiles import load_profile

ALL = tuple(range(8))
SUB = tuple(range(4))
CPU = Resources("native", 8, 0, {"all": ALL, "ime": SUB}, True)
FLAGS = "llvm -device=flex_cpu -profile={} -intrinsics={} -mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v -num-cores=8 -opt-level=1"
V = x60.Panel("rvv", 4, 32, 4)
M = x60.Panel("ime1", 8, 16, 2)


def target(tmp_path, *entries):
    profile = x60.profile("muse_pi_pro", entries)
    path = tmp_path / "panel.json"
    path.write_text(profile.to_json())
    assert load_profile(path) == profile
    families = ",".join(dict.fromkeys(e.family for e in entries))
    return FLAGS.format(path, families)


def graph(m, n, k):
    x = relay.var("x", shape=(m, k), dtype="int8")
    const = relay.const(np.arange(k * n).astype("int8").reshape(n, k))
    return tvm.IRModule.from_expr(relay.Function([x], relay.nn.dense(x, const, out_dtype="int32")))


def extract(mod, flags, *, workers=None, vlen=32, objects=None):
    deploy = fc.CPUDeployment({"rvv": ALL, "ime1": SUB}, vlen, objects or {})
    return fc.extract(
        mod,
        flags,
        protocol="x60",
        toolchain="llvm22",
        numerical="exact",
        resources=CPU,
        deployment=deploy,
        call_cpu_ids={"call0": workers} if workers else None,
    )


def test_opt_in_and_contract(tmp_path):
    assert "row_group" not in builtin_catalog().to_json()
    assert "x60_panel" not in builtin_catalog().to_json()
    for p in (M, V):
        entry = x60.kernel(p, 4)
        assert not list(implementation_checks(entry))
        assert x60.panel_for(entry) == p
        assert entry.instruction.op.reduction == "initialize"
        assert entry.options.row_group == 4
        state = resolve(target(tmp_path, entry))
        assert state.profile.catalog.get(entry.id) == entry
        assert not state.enabled
        assert list(implementation_checks(replace(entry, options=replace(entry.options, unroll=3))))
        assert list(
            implementation_checks(replace(entry, abi=replace(entry.abi, order=("a", "b", "acc"))))
        )
        with pytest.raises(ValueError):
            x60.kernel(p, 0)
    with pytest.raises(ValueError, match="X60"):
        x60.profile("cortex_m4", (x60.kernel(M),))


@pytest.mark.parametrize(
    "p,workers,m,n,k,g",
    [
        (M, SUB, 128, 128, 128, 4),
        (V, ALL, 128, 128, 128, 4),
        (V, SUB, 64, 96, 60, 1),
        (x60.Panel("ime1", 4, 4, 1), SUB, 8, 8, 8, 1),
        (x60.Panel("rvv", 1, 8, 4), ALL, 8, 8, 8, 1),
    ],
)
def test_grouped_panel(tmp_path, p, workers, m, n, k, g):
    entry = x60.kernel(p, g)
    mod = graph(m, n, k)
    flags = target(tmp_path, entry)
    ex = extract(mod, flags, workers=workers)
    assert ex.assessment.layers[0].selected == entry.id
    assert not ex.search_tasks
    f = fc.build_default(ex)
    obj = x60.assemble([p])
    assert dict(f.flex_objects) == {"x60": obj}
    assert ex.assessment.resolution.object_digests["x60"] == hashlib.sha256(obj).hexdigest()
    (inv,) = f.flex_manifest.invocations
    (prim,) = f.function_metadata[inv.symbol].tir_primfuncs.values()
    code = prim.script()
    assert list(map(int, prim.attrs["tir.cpu_affinity"])) == list(workers)
    assert p.symbol in code and f"T.parallel({len(workers)})" in code
    if p.family == "ime1":
        assert p.pack_symbol in code
    ll = f.get_lib().get_source("ll")
    assert "runtime.BindCPUGroup" in ll and "CPU execution policy affinity violation" in ll
    assert p.symbol in ll and "flex_uk_" not in ll
    w = f.get_params()["p0"].numpy()
    expected = (
        np.arange(k * n)
        .astype("int8")
        .reshape(n // p.n, p.n, k // p.step, p.step)
        .transpose(0, 2, 1, 3)
    )
    np.testing.assert_array_equal(w, expected)
    again = fc.build_default(ex, replay=fc.Manifest.from_json(f.flex_manifest.to_json()))
    assert f.flex_manifest == again.flex_manifest


@pytest.mark.parametrize("panel", [M, V])
def test_full_k_uses_abi_length_and_requires_complete_unroll(tmp_path, panel):
    entry = x60.kernel(panel)
    flags = target(tmp_path, entry)
    quantum = panel.step * panel.unroll
    fixed = replace(entry, abi=replace(entry.abi, order=("a", "b", "acc")))
    assert fixed.accepts_reduction(panel.step)
    assert not fixed.accepts_reduction(quantum)
    assert not any(entry.accepts_reduction(k) for k in (0, -quantum, None, True))
    # The leaf initializes once over runtime K. Its native step is not K.
    for k in (quantum, 3 * quantum):
        assert extract(graph(64, 64, k), flags).assessment.layers[0].selected == entry.id
    for k in (panel.step, 3 * quantum - 1):
        assert extract(graph(64, 64, k), flags).assessment.layers[0].selected is None


def test_rejects_bad_runtime_and_replay(tmp_path):
    entry = x60.kernel(V)
    flags = target(tmp_path, entry)
    mod = graph(64, 64, 64)
    with pytest.raises(ValueError):
        extract(mod, flags, vlen=16)
    with pytest.raises(ValueError):
        extract(mod, flags, objects={"x60": b"foreign"})
    f = fc.build_default(extract(mod, flags))
    different = target(tmp_path, x60.kernel(V, 4))
    with pytest.raises(ValueError):
        fc.build_default(extract(mod, different), replay=f.flex_manifest)


def test_fallback_and_mixed_family(tmp_path):
    m = x60.kernel(M, 4)
    v = x60.kernel(V)
    flags = target(tmp_path, m, v)
    assert extract(graph(64, 64, 32), flags).assessment.layers[0].selected == m.id
    for shape in [(8, 64, 32), (64, 64, 40)]:
        ex = extract(graph(*shape), flags)
        assert ex.assessment.layers[0].selected == v.id
    assert extract(graph(8, 48, 13), flags).assessment.layers[0].selected is None


def test_imported_rvv_panel(tmp_path):
    # Reuse the known native RVV panel under a distinct imported symbol.
    symbol = "flex_x60_ext_reference"
    obj = x60.assemble([V])
    import subprocess

    data = subprocess.run(
        [x60._llvm_tool("llvm-objcopy"), "--redefine-sym", f"{V.symbol}={symbol}", "-", "-"],
        input=obj,
        capture_output=True,
        check=True,
    ).stdout
    imported = x60.ImportedPanel("rvv", 4, 32, 1, 4, symbol, hashlib.sha256(data).hexdigest())
    entry = x60.kernel(imported, row_group=4)
    flags = target(tmp_path, entry)
    assert x60.panel_for(entry) == imported
    mod = graph(64, 64, 128)
    for payload in ({}, {"x60_import": obj}, {"x60_import": data[:-1]}):
        with pytest.raises(ValueError, match="object"):
            extract(mod, flags, objects=payload)
    ex = extract(mod, flags, objects={"x60_import": data})
    assert ex.assessment.layers[0].selected == entry.id
    assert ex.assessment.resolution.object_digests["x60_import"] == imported.object_sha256
    factory = fc.build_default(ex)
    assert dict(factory.flex_objects) == {"x60_import": data}
    assert symbol in factory.get_lib().get_source("ll")
    assert fc.build_default(ex, replay=factory.flex_manifest).flex_manifest == factory.flex_manifest
    with pytest.raises(ValueError, match="symbol"):
        extract(
            mod,
            target(tmp_path, x60.kernel(replace(imported, symbol=symbol + "_bad"))),
            objects={"x60_import": data},
        )
    with pytest.raises(ValueError, match="RV64"):
        bad = replace(imported, object_sha256=hashlib.sha256(b"code").hexdigest())
        extract(mod, target(tmp_path, x60.kernel(bad)), objects={"x60_import": b"code"})
    with pytest.raises(ValueError, match="VLEN"):
        extract(mod, flags, objects={"x60_import": data}, vlen=16)


def test_imported_panel_contract():
    sha = "a" * 64
    spec = x60.ImportedPanel("ime1", 16, 8, 8, 2, "flex_x60_ext_i16x8", sha)
    assert spec.fits(128, 128, 128) and not spec.fits(128, 128, 24)
    assert spec.pack_symbol == spec.symbol + "_pack"
    assert x60.panel_for(x60.kernel(spec, 4)) == spec
    with pytest.raises(ValueError):
        x60.kernel(replace(spec, step=1))
    with pytest.raises(ValueError):
        replace(spec, object_sha256="bad")
    with pytest.raises(ValueError):
        replace(spec, symbol="bad name")
    with pytest.raises(ValueError):
        replace(spec, m=0)
    # The data schema permits digests on object slots. The trusted binding
    # distinguishes an imported payload from an object generated on demand.
    with pytest.raises(ValueError, match="contract"):
        x60.panel_for(replace(x60.kernel(M), object_sha256=sha))
    with pytest.raises(ValueError):
        x60.library([x60.kernel(spec)])
    with pytest.raises(ValueError):
        x60.assembly([spec])
    # Renaming the public choice is allowed. Changing the native ABI is not.
    entry = x60.kernel(spec)
    assert x60.panel_for(replace(entry, id="other")) == spec
    with pytest.raises(ValueError):
        x60.panel_for(
            replace(entry, leaf=replace(entry.leaf, native=replace(entry.native, symbol="other")))
        )


def test_external_vector_only_profile():
    from tvm.flex.target.profiles import load_profile

    base = load_profile("muse_pi_pro")
    board = replace(
        base,
        core=replace(
            base.core, name="other", isa=replace(base.core.isa, extensions=("rvv",)), groups=()
        ),
        families=tuple(f for f in base.families if f.name == "rvv"),
    )
    entry = x60.kernel(x60.Panel("rvv", 4, 32, 1))
    assert x60.profile(board, [entry]).catalog.get(entry.id) == entry
    with pytest.raises(ValueError):
        x60.profile(board, [x60.kernel(M)])
    # An external object can use a nonstandard output extent.
    spec = x60.ImportedPanel("rvv", 3, 6, 2, 1, "flex_x60_ext_other", "c" * 64)
    assert x60.panel_for(x60.kernel(spec)) == spec
