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

"""Check data-only lookup, identity and self-contained profile replay."""

from dataclasses import replace
import json
import subprocess
import sys

import pytest
import tvm
from tvm.flex.intrin import Catalog, Codegen, Implementation, builtin_catalog, load_catalog


def test_order_and_index(tmp_path):
    entries = builtin_catalog()
    assert len(entries.entries) >= 4
    (dot,) = entries.find(family="portable_dotp", kind="dot", dtypes=("int8", "int8", "int32"))
    assert dot.id == "i8_dot4" and dot.implementation.mode == "fixed"
    assert entries.get(dot.id) is dot
    assert entries.merge(entries) == entries
    assert entries.digest == Catalog(tuple(reversed(entries.entries))).digest
    assert not entries.find(family="ime1") and not entries.find(family="rvv")
    assert entries.find(kind="multi_dot")[0].implementation.mode == "pair"
    assert entries.find(dtypes=("float32",) * 3)[0].implementation.mode == "kernel"
    path = tmp_path / "kernels.json"
    path.write_text(entries.to_json())
    assert load_catalog(path) == entries
    with pytest.raises(ValueError, match="conflict"):
        entries.merge(Catalog((replace(dot, priority=10),)))
    with pytest.raises(ValueError, match="unknown"):
        entries.get("absent")


def test_provider_is_not_executable_metadata(tmp_path):
    dot = builtin_catalog().get("i8_dot4")
    with pytest.raises(ValueError, match="provider"):
        Catalog((replace(dot, implementation=Implementation("fixed", "arbitrary_plugin")),))
    with pytest.raises(ValueError, match="provider"):
        Catalog((replace(dot, implementation=Implementation("kernel", "dot_i8_v1")),))
    with pytest.raises(ValueError, match="provider"):
        Catalog((replace(dot, implementation=Implementation("fixed", "dot_i8_v1", 2)),))
    path = tmp_path / "corrupt.json"
    path.write_text('{"entries":[],"version":1,"version":2}')
    with pytest.raises(ValueError, match="duplicate"):
        load_catalog(path)
    path.write_text('{"entries":[]}')
    with pytest.raises(ValueError, match="version"):
        load_catalog(path)


def test_lookup_does_not_materialize():
    code = """
import sys
from tvm.flex.intrin import builtin_catalog, Catalog
a=builtin_catalog()
b=Catalog.from_json(a.to_json())
assert b.find(family="portable_dotp")
assert "tvm.flex.intrin.artifact" not in sys.modules
assert "tvm.flex.intrin.tensorize" not in sys.modules
assert "tvm.flex.workload" not in sys.modules
assert "tvm.tir.tensor_intrin" not in sys.modules
print(b.digest)
"""
    assert (
        subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        == builtin_catalog().digest
    )


def test_requested_catalog_snapshot(tmp_path):
    from tvm.flex.target import Profile, load_profile, resolve

    portable = "llvm -device=flex_cpu -profile=host_scalar"
    base = load_profile("host_scalar")
    assert base.version == 1
    assert {family.name for family in base.families} == {"portable_dotp", "portable_multi_dotp"}
    plain = tvm.target.Target(portable)
    assert str(plain.attrs["flex-profile-data"]).startswith("v1_")
    target = tvm.target.Target(portable + " -intrinsics=portable_dotp")
    assert str(target.attrs["flex-profile-data"]).startswith("v2_")
    profile = resolve(target).profile
    assert profile.version == 2 and Profile.from_json(profile.to_json()) == profile
    assert {e.id for e in profile.catalog.entries} == {"i8_dot4", "f32_dot4"}
    assert tvm.ir.structural_equal(tvm.target.Target(str(target)), target)
    assert resolve(tvm.target.Target(target.export())) == resolve(target)
    assert resolve(tvm.ir.load_json(tvm.ir.save_json(target))) == resolve(target)
    # Adding a request to an old, already embedded v1 profile never pulls in new code.
    attrs = dict(plain.export())
    attrs["intrinsics"] = ["portable_dotp"]
    old = resolve(tvm.target.Target(attrs))
    assert old.profile.version == 1 and not old.enabled


def test_local_catalog_snapshot(tmp_path):
    from tvm.flex.target import load_profile, resolve

    contract = load_profile("host_scalar").to_dict()
    contract.update(version=2, catalog="lib/entries.json")
    path = tmp_path / "lab.json"
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="catalog"):
        load_profile(path)
    lib = tmp_path / "lib"
    lib.mkdir()
    entries = lib / "entries.json"
    kernel = builtin_catalog().get("i8_dot4")
    custom = replace(kernel, id="private_i8", options=Codegen(inline="never"))
    entries.write_text(Catalog((custom,)).to_json())
    spec = f"c -device=flex_cpu -profile={path} -intrinsics=portable_dotp"
    target = tvm.target.Target(spec)
    snap = resolve(target)
    assert snap.profile.catalog.entries == (custom,)
    assert str(tmp_path) not in snap.to_json()
    entries.write_text(Catalog((kernel,)).to_json())
    assert resolve(spec).digest != snap.digest
    path.rename(tmp_path / "moved.json")
    entries.rename(tmp_path / "moved-catalog.json")
    assert resolve(str(target)) == snap
    code = """
import sys
from tvm.flex.target import resolve
snapshot=resolve(sys.argv[1])
assert snapshot.profile.catalog.entries[0].id=="private_i8"
assert "tvm.flex.intrin.tensorize" not in sys.modules
assert "tvm.flex.workload" not in sys.modules
print(snapshot.digest)
"""
    assert (
        subprocess.check_output([sys.executable, "-c", code, str(target)], text=True).strip()
        == snap.digest
    )


def test_invalid_catalog_reference(tmp_path):
    from tvm.flex.target import load_profile

    data = load_profile("host_scalar").to_dict()
    path = tmp_path / "profile.json"
    for ref in ("/tmp/catalog.json", "https://invalid.invalid/unknown.json", "bad.py"):
        path.write_text(json.dumps(dict(data, version=2, catalog=ref)))
        with pytest.raises(ValueError, match="catalog"):
            load_profile(path)
