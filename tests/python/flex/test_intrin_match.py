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

"""An occurrence needs an exact storage, arithmetic and execution contract."""

from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.intrin import Catalog, builtin_catalog, Requirements
from tvm.flex.target import assess, resolve, load_profile
from tvm.flex.target.catalog import CatalogProfile
from tvm.flex.workload import describe

HOST = "llvm -device=flex_cpu -profile=host_scalar"
DOT = HOST + " -intrinsics=portable_dotp"
BOTH = HOST + " -intrinsics=portable_multi_dotp,portable_dotp"
DSP = "c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp"


def dense(n=4, k=8, dtype="int8", *, dynamic=False, offset=None):
    x = relay.var("x", shape=(2, k), dtype=dtype)
    w = (
        relay.var("w", shape=(n, k), dtype=dtype)
        if dynamic
        else relay.const(np.zeros((n, k), dtype))
    )
    if offset is not None:
        z = relay.const(offset)
        return relay.qnn.op.dense(x, w, z, z, relay.const(0.25), relay.const(0.125), units=n)
    return relay.nn.dense(x, w, out_dtype="float32" if dtype == "float32" else "int32")


def check(target, expr):
    report = describe(tvm.IRModule.from_expr(expr))
    return assess(target, report).layers[-1]


def codes(layer):
    return {reason.code for match in layer.candidates for reason in match.reasons}


def test_optional_implementation_selection():
    assert not resolve(HOST).enabled
    assert not check(HOST, dense()).candidates
    assert resolve(BOTH).enabled == ("portable_multi_dotp", "portable_dotp")
    got = check(BOTH, dense())
    assert got.eligible_families == ("portable_multi_dotp", "portable_dotp")
    assert got.selected == "i8_multi4"
    assert got.candidates[0].packed_bytes == 32
    assert check(DOT + ",portable_multi_dotp", dense()).selected == "i8_dot4"
    assert check(BOTH, dense(n=3)).selected == "i8_dot4"
    assert check(BOTH, dense(dtype="float32")).selected == "f32_dot4"
    assert check(DSP, dense(k=6)).selected == "arm_dot2"
    assert check(DOT, dense(k=6)).selected is None


def test_rejections_do_not_enable_unavailable_kernels():
    from leaf_fixtures import with_updates

    target = "llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=rvv,ime1"
    assert check(target, dense()).selected is None
    missing = check(with_updates(target), dense())
    # Missing vector flags and no verified IME deployment. M=2 is too small for IME.
    assert codes(missing) == {"target", "shape", "affinity"} and missing.selected is None
    assert "shape" in codes(check(BOTH, dense(k=7)))
    assert "packing" in codes(check(BOTH, dense(dynamic=True)))
    assert check(BOTH, dense(dynamic=True)).selected == "i8_dot4"
    assert "accumulator" in codes(check(DOT, dense(k=150000, dynamic=True)))
    assert "dtype" in codes(check(DOT, dense(dtype="uint8")))
    x = relay.var("x", shape=(1, 3))
    assert "operation" in codes(check(DOT, x + x))


@pytest.mark.parametrize(
    "dtype,offset,eligible,delta",
    [
        ("int8", 0, True, 0),
        ("int8", 4, False, None),
        ("uint8", 128, True, -128),
        ("uint8", 0, False, None),
        ("uint8", 129, False, None),
    ],
)
def test_exact_qnn_only(dtype, offset, eligible, delta):
    layer = check(BOTH, dense(dtype=dtype, offset=offset))
    if eligible:
        assert layer.selected == "i8_multi4"
        assert layer.candidates[0].shifts == (delta, delta)
    else:
        assert layer.selected is None and "zero_point" in codes(layer)


def test_pointwise_contract():
    x = relay.var("x", shape=(1, 2, 3, 8), dtype="int8")
    w = relay.const(np.ones((1, 1, 8, 4), dtype="int8"))

    def conv(**options):
        return relay.nn.conv2d(
            x, w, data_layout="NHWC", kernel_layout="HWIO", out_dtype="int32", **options
        )

    assert check(BOTH, conv()).selected == "i8_multi4"
    assert "layout" in codes(check(BOTH, conv(strides=(2, 2))))
    x = relay.var("x", shape=(1, 8, 2, 3), dtype="int8")
    w = relay.const(np.ones((4, 8, 1, 1), dtype="int8"))
    assert "layout" in codes(check(DOT, relay.nn.conv2d(x, w, out_dtype="int32")))


def custom(tmp_path, entries):
    profile = CatalogProfile(
        **{
            **load_profile("host_scalar").to_dict(),
            "version": 2,
            "catalog": Catalog(tuple(entries)),
        }
    )
    path = tmp_path / "local.json"
    path.write_text(profile.to_json())
    return f"llvm -device=flex_cpu -profile={path} -intrinsics=portable_dotp"


def test_priorities_and_ambiguity(tmp_path):
    k = builtin_catalog().get("i8_dot4")
    other = replace(k, id="other_dot", priority=4)
    layer = check(custom(tmp_path, [k, other]), dense())
    assert layer.selected == "other_dot"
    ambiguous = check(custom(tmp_path, [k, replace(other, priority=k.priority)]), dense())
    assert ambiguous.selected is None and "ambiguous" in codes(ambiguous)


@pytest.mark.parametrize(
    "requires,reason",
    [
        (Requirements(kinds=("c",)), "backend"),
        (Requirements(runtimes=("crt",)), "runtime"),
        (Requirements(extensions=("sve",)), "extension"),
        (Requirements(scope="sram"), "memory"),
        (Requirements(alignment=16), "alignment"),
        (Requirements(workspace=128), "workspace"),
    ],
)
def test_resource_rejections(tmp_path, requires, reason):
    k = replace(builtin_catalog().get("i8_dot4"), requirements=requires)
    layer = check(custom(tmp_path, [k]), dense())
    assert layer.selected is None and reason in codes(layer)


def test_unsupported_layout_and_generator(tmp_path):
    k = builtin_catalog().get("i8_dot4")
    custom_layout = replace(k.instruction.layout, rhs_order="kn")
    k = replace(k, instruction=replace(k.instruction, layout=custom_layout))
    assert "layout" in codes(check(custom(tmp_path, [k]), dense()))
    other = replace(k, instruction=replace(k.instruction, op=replace(k.instruction.op, k=6)))
    assert "implementation" in codes(check(custom(tmp_path, [other]), dense()))
