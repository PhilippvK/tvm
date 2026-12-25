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

"""LLVM Ramp values with scalable lane counts, independent of automatic loop rewrites."""

import re

import numpy as np
import pytest

import tvm
import tvm.testing
from tvm import tir
from tvm.target import codegen


def _target(arch):
    if arch not in codegen.llvm_get_targets():
        pytest.skip(f"LLVM was built without {arch}")
    if arch == "riscv64":
        if codegen.llvm_version_major() < 14:
            pytest.skip("RVV 1.0 codegen requires LLVM 14 or newer")
        return tvm.target.Target(
            "llvm -mtriple=riscv64-linux-gnu -mcpu=generic-rv64 -mattr=+m,+a,+f,+d,+c,+v -mabi=lp64d"
        )
    if codegen.llvm_version_major() < 15:
        pytest.skip("SVE codegen tests require LLVM 15 or newer")
    return tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mattr=+sve")


def _compile(target, args, body):
    func = (
        tir.PrimFunc(args, body)
        .with_attr("global_symbol", "ramp_value")
        .with_attr("target", target)
    )
    return codegen.build_module(tvm.IRModule({"ramp_value": func}), target)


def _stepvector_name():
    return (
        "llvm.stepvector" if codegen.llvm_version_major() >= 20 else "llvm.experimental.stepvector"
    )


@tvm.testing.requires_llvm
@pytest.mark.parametrize("arch", ["riscv64", "aarch64"])
@pytest.mark.parametrize(
    "dtype,factor",
    [
        ("int8", 8),
        ("uint8", 8),
        ("int16", 4),
        ("uint16", 4),
        ("int32", 4),
        ("uint32", 2),
        ("int64", 2),
        ("uint64", 2),
    ],
)
def test_dynamic_ramp_value(arch, dtype, factor):
    target = _target(arch)
    lanes = tir.vscale() * factor
    out = tir.decl_buffer([1024], dtype, "out")
    base = tir.Var("base", dtype)
    stride = tir.Var("stride", dtype)
    value = tir.Ramp(base, stride, lanes)
    store = tir.BufferStore(out, value, [tir.Ramp(0, 1, lanes)])
    lib = _compile(target, [out.data, base, stride], store)
    ll = lib.get_source("ll")
    width = tvm.DataType(dtype).bits
    assert f"@{_stepvector_name()}.nxv{factor}i{width}(" in ll
    assert f"<vscale x {factor} x i{width}>" in ll
    asm = lib.get_source("asm")
    if arch == "riscv64":
        assert "vid.v" in asm
    else:
        assert re.search(r"\bindex\s+z\d+\.", asm)


@tvm.testing.requires_llvm
def test_rvv_affine_lane_selection():
    # Supply the scalable expression directly. This does not depend on #19776.
    target = _target("riscv64")
    lanes = 4 * tir.vscale()
    out = tir.decl_buffer([256], "int32", "out")
    value = tir.Ramp(5, 3, lanes)
    selected = tir.Select(value < tir.Broadcast(29, lanes), value, tir.Broadcast(-1, lanes))
    store = tir.BufferStore(out, selected, [tir.Ramp(0, 1, lanes)])
    lib = tvm.build(tir.PrimFunc([out], store), target=target, name="ramp_select")
    # Backends can fuse the multiply and add or store whole register groups.
    assert "vid.v" in lib.get_source("asm")
    assert "select <vscale x 4 x i1>" in lib.get_source("ll")


@tvm.testing.requires_llvm
def test_scalable_contiguous_address_needs_no_stepvector():
    target = _target("riscv64")
    src, dst = [tir.decl_buffer([256], "int32", name) for name in ("src", "dst")]
    indices = [tir.Ramp(0, 1, 4 * tir.vscale())]
    store = tir.BufferStore(dst, tir.BufferLoad(src, indices), indices)
    lib = _compile(target, [src.data, dst.data], store)
    assert _stepvector_name() not in lib.get_source("ll")
    assert "vid.v" not in lib.get_source("asm")


@tvm.testing.requires_llvm
@pytest.mark.parametrize(
    "dtype,reason",
    [
        ("float32", "integer"),
        ("int4", "at least 8"),
        ("uint4", "at least 8"),
        ("uint1", "at least 8"),
    ],
)
def test_unsupported_scalable_values(dtype, reason):
    # Reject the type before handing an invalid intrinsic to LLVM.
    if codegen.llvm_version_major() < 13:
        reason = "LLVM 13 or newer"
    base = tir.Var("base", dtype)
    value = tir.Ramp(base, 1, 4 * tir.vscale())
    with pytest.raises(tvm.TVMError, match=reason):
        _compile(tvm.target.Target("llvm"), [base], tir.Evaluate(value))


@tvm.testing.requires_llvm
def test_pre_13_scalable_integer_diagnostic():
    if codegen.llvm_version_major() >= 13:
        pytest.skip("Only LLVM before 13 lacks stepvector")
    # Reach the version guard with an otherwise valid dtype, even without RVV or SVE.
    value = tir.Ramp(5, 3, 4 * tir.vscale())
    with pytest.raises(tvm.TVMError, match="Scalable ramps require LLVM 13 or newer"):
        _compile(tvm.target.Target("llvm"), [], tir.Evaluate(value))


@tvm.testing.requires_llvm
def test_fixed_ramp_value():
    out = tir.decl_buffer([8], "int32", "out")
    store = tir.BufferStore(out, tir.Ramp(19, -3, 8), [tir.Ramp(0, 1, 8)])
    lib = tvm.build(tir.PrimFunc([out], store), target="llvm", name="fixed_ramp")
    arr = tvm.nd.empty([8], "int32")
    lib(arr)
    np.testing.assert_array_equal(arr.numpy(), 19 - 3 * np.arange(8, dtype="int32"))
    assert "stepvector" not in lib.get_source("ll")


if __name__ == "__main__":
    tvm.testing.main()
