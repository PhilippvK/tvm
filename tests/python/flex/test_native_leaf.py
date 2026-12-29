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

"""An external library with no board, ISA, kernel-name or fixed-width dependencies."""
from dataclasses import replace
from hashlib import sha256
import pytest

from tvm.flex.intrin import (
    ABI,
    Catalog,
    Codegen,
    Implementation,
    Instruction,
    Kernel,
    Layout,
    Leaf,
    Machine,
    Native,
    Operation,
    Requirements,
)
from tvm.flex.intrin.library import bind, validate
from tvm.flex.intrin.native import NativeCode, link_objects, panel_for

PAYLOAD = b"unit-test-only"
DIGEST = sha256(PAYLOAD).hexdigest()


def declaration(imported=False):
    return Kernel(
        "example",
        "product",
        Instruction(
            Operation("gemm", 6, 10, 4, "int8", "int8", "int32", "initialize"),
            Layout(strides="strided"),
        ),
        ABI("int8", "int8", "int32", "pointer", "void", ("a", "b", "acc", "k", "ldc")),
        Implementation("kernel", "tile_provider"),
        Requirements(kinds=("llvm",), runtimes=("cpp",)),
        Codegen(inline="never", unroll=3, row_group=2),
        object_sha256=DIGEST if imported else None,
        leaf=Leaf(
            machine=Machine(xlen=64),
            native=Native(
                tile=(2, 5, 2),
                library="math",
                symbol="product_block",
                pack_symbol="gather_rows",
                vector_bytes=64,
            ),
        ),
    )


def inspect(entries, data):
    if data != PAYLOAD:
        raise ValueError("unrecognized object")


def test_exact_external_block_and_lazy_objects():
    calls = []

    def build(entries):
        calls.append(entries)
        return PAYLOAD

    entry = bind(declaration(), NativeCode(assemble=build, verify=inspect), source=b"test source")
    cat = Catalog.from_json(Catalog((entry,)).to_json())
    assert cat.entries == (entry,)
    panel = panel_for(entry)
    assert (panel.m, panel.n, panel.step, panel.unroll) == (6, 10, 4, 3)
    assert panel.blocking == (3, 2, 2)
    assert panel.pack_symbol == "gather_rows"
    assert panel.fits(12, 20, 24) and not panel.fits(12, 20, 20)
    assert not calls
    assert link_objects(cat.entries, {}) == {"math": PAYLOAD}
    assert calls == [(entry,)]
    for supplied in ({"math": PAYLOAD}, {"other": PAYLOAD}):
        with pytest.raises(ValueError, match="object"):
            link_objects(cat.entries, supplied)


def test_native_binding_rejects_contract_substitution():
    entry = bind(declaration(True), NativeCode(verify=inspect), source=b"import validator")
    validate(replace(entry, id="public_alias", priority=17))
    assert link_objects((entry,), {"math": PAYLOAD}) == {"math": PAYLOAD}
    for supplied in ({}, {"math": b"wrong"}):
        with pytest.raises(ValueError, match="object"):
            link_objects((entry,), supplied)
    stale = (
        replace(entry, leaf=replace(entry.leaf, identity="f" * 64)),
        replace(
            entry, leaf=replace(entry.leaf, native=replace(entry.leaf.native, symbol="unknown"))
        ),
        replace(entry, options=replace(entry.options, unroll=1)),
        replace(entry, implementation=Implementation("kernel", "different")),
        replace(entry, object_sha256="b" * 64),
    )
    for item in stale:
        with pytest.raises(ValueError):
            link_objects((item,), {"math": PAYLOAD})


@pytest.mark.parametrize(
    "changes",
    [
        dict(tile=(1, 3, 1)),
        dict(tile=(2, 0, 2)),
        dict(pack_symbol="bad name"),
        dict(symbol=""),
        dict(library=""),
        dict(tile=(2, 5)),
        dict(vector_bytes=-1),
    ],
)
def test_bad_native_geometry_or_symbols(changes):
    e = declaration()
    with pytest.raises(ValueError):
        e = replace(e, leaf=replace(e.leaf, native=replace(e.leaf.native, **changes)))
        bind(e, NativeCode(assemble=lambda entries: PAYLOAD, verify=inspect), source=b"no")


def test_one_symbol_cannot_mean_two_different_register_geometries():
    code = NativeCode(assemble=lambda entries: PAYLOAD, verify=inspect)
    a = declaration()
    b = replace(
        a, id="other", instruction=replace(a.instruction, op=replace(a.instruction.op, m=12))
    )
    entries = [bind(e, code, source=b"single generator") for e in (a, b)]
    with pytest.raises(ValueError, match="symbol"):
        link_objects(entries, {})
    # Row groups change the outer program only.
    c = replace(a, id="group", options=replace(a.options, row_group=1))
    assert (
        link_objects((entries[0], bind(c, code, source=b"single generator")), {})["math"] == PAYLOAD
    )


def experiment(
    tmp_path, *, features=None, width=64, cpus=(8, 12), tune=False, widths=None, other=None
):
    """Compile a synthetic placement contract. No opaque test bytes are executed."""
    import numpy as np
    import tvm
    from tvm import relay
    from tvm.flex.dispatch import compiler as fc, Resources
    from tvm.flex.target.catalog import CatalogProfile
    from tvm.flex.target.model import Family, CoreGroup
    from tvm.flex.target.profiles import load_profile

    entry = declaration(True)
    native = replace(entry.native, mabi="lp64d", mattr=("+v",), pool_extensions=("x_pool",))
    entry = replace(
        entry,
        leaf=replace(entry.leaf, native=native),
        requirements=replace(entry.requirements, extensions=("x_pool", "x_accel")),
    )
    entry = bind(entry, NativeCode(verify=inspect), source=b"synthetic object checker")
    base = load_profile("muse_pi_pro")
    profile = replace(
        base,
        name="custom",
        core=replace(
            base.core,
            name="other",
            isa=replace(base.core.isa, extensions=("rvv", "x_accel", "x_pool", "x_extra")),
            count=4,
            groups=(CoreGroup("pair", 2),),
        ),
        families=(Family("product", ("x_accel",), "pair"),),
    )
    desc = CatalogProfile(
        **{
            **profile.to_dict(),
            "version": 2,
            "catalog": Catalog((entry, other) if other else (entry,)),
        }
    )
    config = tmp_path / "custom.json"
    config.write_text(desc.to_json())
    all_ids = (8, 10, 12, 14)
    pool = Resources("native", 4, 1 << 20, {"all": all_ids, "pair": (8, 12)}, True)
    deployment = fc.CPUDeployment(
        features or {"x_pool": all_ids, "x_accel": (8, 12)},
        width,
        {"math": PAYLOAD},
        {i: width for i in all_ids} if widths is None else widths,
    )
    a = relay.var("data", shape=(24, 24), dtype="int8")
    b = relay.const(np.arange(20 * 24).astype("int8").reshape(20, 24))
    mod = tvm.IRModule.from_expr(relay.nn.dense(a, b, out_dtype="int32"))
    return fc.extract(
        mod,
        f"llvm -device=flex_cpu -profile={config} -intrinsics=product "
        "-mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v -num-cores=4 -opt-level=1",
        numerical="exact",
        protocol="geometry",
        toolchain="llvm",
        resources=pool,
        deployment=deployment,
        call_cpu_ids={"call0": cpus},
        tune_panels=tune,
    )


def test_native_lowering_uses_capabilities_and_opaque_ids(tmp_path):
    from tvm.flex.dispatch import compiler as fc

    ex = experiment(tmp_path)
    assert ex.assessment.layers[0].selected == "example"
    result = fc.build_default(ex)
    assert dict(result.flex_objects) == {"math": PAYLOAD}
    assert [t.execution.cpu_ids for t in ex.study.tasks if t.kernel] == [(8, 12)]
    ll = result.get_lib().get_source("ll")
    assert "@product_block" in ll and "@gather_rows" in ll
    assert tuple(result.get_params()["p0"].shape) == (2, 6, 10, 4)
    assert fc.build_default(ex, replay=result.flex_manifest).flex_manifest == result.flex_manifest
    assert experiment(tmp_path, tune=True).search_tasks


@pytest.mark.parametrize(
    "changes",
    [
        dict(width=32),
        dict(cpus=(8, 10)),
        dict(features={"x_pool": (8, 10, 12, 14), "x_accel": (8, 10)}),
        dict(features={"x_pool": (8, 12), "x_accel": (8, 12)}),
        dict(widths={8: 64, 10: 64, 12: 64}),
    ],
)
def test_native_lowering_checks_actual_placements(tmp_path, changes):
    with pytest.raises(ValueError):
        experiment(tmp_path, tune=True, **changes)


@pytest.mark.parametrize("reason", ["width", "extension", "pool", "abi"])
def test_disjoint_contracts_share_a_family(tmp_path, reason):
    """Do not generate code for a high-priority candidate that cannot run."""
    from tvm.flex.dispatch import compiler as fc

    other = declaration()
    req = other.requirements
    kwargs = {}
    if reason == "width":
        kwargs["vector_bytes"] = 32
    elif reason == "extension":
        req = replace(req, extensions=("x_extra",))
    elif reason == "pool":
        kwargs["pool_extensions"] = ("x_extra",)
    else:
        kwargs["mabi"] = "ilp32"
    spec = replace(other.native, library="unused", **kwargs)
    other = replace(
        other, id="optional", priority=10, requirements=req, leaf=replace(other.leaf, native=spec)
    )

    def unexpected(entries):
        raise AssertionError("generator ran for an ineligible variant")

    other = bind(other, NativeCode(assemble=unexpected, verify=inspect), source=b"unused")
    ex = experiment(tmp_path, other=other)
    assert ex.assessment.layers[0].selected == "example"
    result = fc.build_default(ex)
    assert dict(result.flex_objects) == {"math": PAYLOAD}
    assert "optional" in ex.assessment.resolution.excluded


def test_native_fixed_rejects_conflicting_partial_evidence(tmp_path):
    with pytest.raises(ValueError, match="VLEN"):
        experiment(tmp_path, widths={8: 64, 10: 64, 12: 64, 14: 32})


def test_vectors_optional_on_nonvector_deployment():
    from tvm.flex.dispatch import compiler as fc

    assert fc.CPUDeployment({}, 0).vector_bytes == 0
    with pytest.raises(ValueError, match="vector"):
        fc.CPUDeployment({}, -1)
