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

"""An exact RVV VLEN is an explicit deployment contract, independent of Zvl."""

from dataclasses import replace
import re

import pytest
import tvm
from tvm import te
from tvm.flex.target import load_profile, resolve
from tvm.target import Target

BASE = (
    "llvm -device=flex_cpu -profile=muse_pi_pro -intrinsics=rvv "
    "-mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v"
)
EXACT = " -flex-rvv-vlen=256"


def _build(target, imported=None):
    a = te.placeholder((8, 64), name="A", dtype="int32")
    b = te.compute(a.shape, lambda i, j: a[i, j] + 1, name="B")
    schedule = te.create_schedule(b.op)
    schedule[b].parallel(b.op.axis[0])
    if imported:
        schedule[b].pragma(b.op.axis[0], "import_llvm", imported)
    return tvm.build(schedule, [a, b], target=target, name="add_one").get_source("ll")


def _ranges(ir):
    groups = dict(re.findall(r"^attributes (#\d+) = \{(.*)\}$", ir, re.M))
    return {
        fn: re.findall(r"vscale_range\((\d+),(\d+)\)", groups[group])
        for fn, group in re.findall(r"^define [^@\n]*@([^ (]+)\(.*?\).*? (#\d+)\b", ir, re.M)
    }


@pytest.mark.parametrize("bits", [128, 256, 512])
def test_exact_width_propagates_to_workers(bits):
    target = Target(BASE + f" -flex-rvv-vlen={bits}")
    state = resolve(target)
    assert state.options["flex-rvv-vlen"] == bits
    assert resolve(Target(target.export())).digest == state.digest
    assert resolve(BASE).digest != state.digest
    ir = _build(target)
    # Weak FP16 conversion builtins are separate support code.
    funcs = {
        name: attrs
        for name, attrs in _ranges(ir).items()
        if name.startswith(("add_one", "__tvm_parallel_lambda"))
    }
    assert "add_one" in funcs and any("lambda" in name for name in funcs)
    scale = str(bits // 64)
    assert all(value == [(scale, scale)] for value in funcs.values())
    for limit in ("min", "max"):
        assert f"riscv-v-vector-bits-{limit}:int={bits}" in ir


@pytest.mark.parametrize("extra", ["", ",+zvl256b", " -vector-width=256"])
def test_hints_never_set_exact_range(extra):
    assert "vscale_range" not in _build(Target(BASE + extra))


def test_non_flex_and_machine_defaults():
    assert "vscale_range" not in _build("llvm -mtriple=riscv64-linux-gnu -mattr=+v,+zvl256b")
    assert "vscale_range" not in _build("llvm -device=flex_cpu -profile=host_scalar")


@pytest.mark.parametrize(
    "spec,reason",
    [
        ("llvm -mtriple=riscv64-linux-gnu -mattr=+v" + EXACT, "flex_cpu"),
        ("c -device=flex_cpu -profile=muse_pi_pro" + EXACT, "flex-rvv-vlen"),
        ("llvm -device=flex_cpu -profile=host_scalar" + EXACT, "RVV"),
        (BASE.replace(",+v", "") + EXACT, "RVV"),
        (BASE + ",+zvl512b" + EXACT, "zvl"),
        (BASE + ",+zvlbad" + EXACT, "zvl"),
        (BASE + ",-zve32x" + EXACT, "RVV"),
        (BASE + " -vector-width=128" + EXACT, "vector-width"),
        (BASE + " -cl-opt=-riscv-v-vector-bits-min:int=128" + EXACT, "cl-opt"),
        (BASE + " -cl-opt=--riscv-v-vector-bits-max:int=512" + EXACT, "cl-opt"),
    ],
)
def test_incompatible_contract(spec, reason):
    with pytest.raises((ValueError, tvm.error.TVMError), match=reason):
        Target(spec)


@pytest.mark.parametrize("bits", [-1, 0, 64, 192, 131072])
def test_invalid_width(bits):
    with pytest.raises((ValueError, tvm.error.TVMError), match="power of two"):
        Target(BASE + f" -flex-rvv-vlen={bits}")


def test_profile_bounds_and_minimum(tmp_path):
    profile = load_profile("muse_pi_pro")
    core = profile.core
    isa = replace(core.isa, vector=replace(core.isa.vector, min_bits=256, max_bits=512))
    profile = replace(profile, core=replace(core, isa=isa))
    path = tmp_path / "device.json"
    path.write_text(profile.to_json())
    spec = BASE.replace("muse_pi_pro", str(path))
    for bits in (128, 1024):
        with pytest.raises((ValueError, tvm.error.TVMError), match="bounds"):
            Target(spec + f" -flex-rvv-vlen={bits}")
    target = Target(spec + ",+zvl128b,+zvl256b -vector-width=512 -flex-rvv-vlen=512")
    path.unlink()
    assert resolve(Target(target.export())).options["flex-rvv-vlen"] == 512
    assert "vscale_range(8,8)" in _build(target)


def test_conflicting_import_rejected():
    code = "define void @other() vscale_range(2,2) { ret void }\n"
    with pytest.raises(tvm.error.TVMError, match="vscale_range"):
        _build(BASE + EXACT, code)
