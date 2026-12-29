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

"""Conservative eligibility for unmodified workloads and exact integer recoding proofs."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.target import Memory, assess, exact_recode, load_profile
from tvm.flex.workload import Quantization, describe

K1 = "llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=ime1,rvv"


def quantized_dense(size=3, dynamic=False):
    x = relay.var("x", shape=(1, size), dtype="uint8")
    w = relay.const(np.resize(np.array([[0, 1, 1], [-1, 0, 4]], "int8"), (2, size)))
    zero = relay.var("zero", shape=(), dtype="int32") if dynamic else relay.const(128)
    expr = relay.qnn.op.dense(
        x,
        w,
        zero,
        relay.const(np.array([1, -1], "int32")),
        relay.const(0.25),
        relay.const(np.array([0.125, 0.5], "float32")),
        units=2,
    )
    return tvm.IRModule.from_expr(expr)


def profile_target(tmp_path, *, types=None, memory=()):
    profile = load_profile("host_scalar")
    if types:
        isa = replace(profile.core.isa, scalar_dtypes=types)
        profile = replace(profile, core=replace(profile.core, isa=isa))
    if memory:
        profile = replace(profile, board=replace(profile.board, memory=memory))
    path = tmp_path / "profile.json"
    path.write_text(profile.to_json())
    return tvm.target.Target(f"llvm -device=flex_cpu -profile={path}")


@pytest.mark.parametrize(
    "old,new,delta",
    [
        ("int8", "uint8", 128),
        ("uint8", "int8", -128),
        ("int8", "int16", 0),
        ("uint8", "int16", 0),
        ("int8", "uint16", 128),
        ("int8", "int8", 0),
    ],
)
def test_exact_recode(old, new, delta):
    lo, hi = np.iinfo(old).min, np.iinfo(old).max
    quant = Quantization("weight", 1, old, (0.5, 0.25), (lo, hi), axis=0)
    proof = exact_recode(quant, new)
    assert proof.delta == delta
    assert proof.destination == replace(quant, dtype=new, zero_point=(lo + delta, hi + delta))
    codes = np.arange(lo, hi + 1, dtype="int32")
    shifted = (codes + proof.delta).astype(new).astype("int32")
    for before, after in zip(quant.zero_point, proof.destination.zero_point):
        np.testing.assert_array_equal(codes - before, shifted - after)
    assert proof.source == quant


def test_compensated_dot_product():
    report = describe(quantized_dense())
    dense = next(iter(report.workloads.values()))
    qx, qw = dense.quantization
    x = np.arange(256 * 3, dtype="int32").reshape(256, 3) % 256
    w = np.array([[0, 1, 1], [-1, 0, 4]], "int32")
    dot = (x - qx.zero_point[0]) @ (w.T - np.array(qw.zero_point))
    for lhs, rhs in (("int8", "uint8"), ("int16", "int16"), ("uint8", "int8")):
        a, b = exact_recode(qx, lhs), exact_recode(qw, rhs)
        stored_x = (x + a.delta).astype(lhs).astype("int32")
        stored_w = (w + b.delta).astype(rhs).astype("int32")
        actual = (stored_x - a.destination.zero_point[0]) @ (
            stored_w.T - np.array(b.destination.zero_point)
        )
        np.testing.assert_array_equal(dot, actual)
    assert dense.accumulator.fits


def test_unproven_recodes():
    quant = Quantization("input", 0, "int16", (0.5,), (0,))
    with pytest.raises(ValueError, match="narrow"):
        exact_recode(quant, "int8")
    with pytest.raises(ValueError, match="zero_point"):
        exact_recode(replace(quant, zero_point=None), "uint16")
    with pytest.raises(ValueError, match="integral"):
        exact_recode(quant, "float32")


def test_scalar_and_request_evidence():
    mod = quantized_dense()
    before = mod.astext()
    report = describe(mod)
    from leaf_fixtures import with_updates

    result = assess(with_updates(K1), report)
    assert result.report is report and mod.astext() == before
    assert result.resolution.requested == ("ime1", "rvv")
    (layer,) = result.layers
    assert layer.occurrence_id == report.occurrences[0].id
    assert layer.workload_id == report.occurrences[0].workload_id
    assert not layer.scalar_errors and not layer.rewrite_blockers
    assert not layer.eligible_families
    assert "affinity" in result.resolution.unavailable["ime1"]
    assert result.require_scalar() is result


@pytest.mark.parametrize("size,dynamic,reason", [(150000, False, "overflow"), (3, True, "unknown")])
def test_bounds_block_rewrite_but_keep_scalar(size, dynamic, reason):
    report = describe(quantized_dense(size, dynamic))
    result = assess(K1, report).require_scalar()
    (layer,) = result.layers
    assert reason in " ".join(layer.rewrite_blockers)
    assert not layer.eligible_families


def test_profile_limits(tmp_path):
    report = describe(quantized_dense())
    profile = profile_target(tmp_path, types=("int8", "int32"))
    result = assess(profile, report)
    with pytest.raises(ValueError, match="uint8"):
        result.require_scalar()
    # Stage 4 normalizes qnn.dense to dense. Count both storage types,
    # and keep the floating point scales out of the data-type requirement.
    missing_weight = profile_target(tmp_path, types=("uint8", "int32"))
    with pytest.raises(ValueError, match=r"types int8$"):
        assess(missing_weight, report).require_scalar()
    both = profile_target(tmp_path, types=("uint8", "int8", "int32"))
    assess(both, report).require_scalar()
    fits = profile_target(tmp_path, memory=(Memory("tiny", 2), Memory("rom", 6, 4)))
    check = assess(fits, report).require_scalar()
    assert check.layers[0].weight_spaces == ("rom",)
    assert check.resolution.digest != result.resolution.digest
    unknown = profile_target(tmp_path, memory=(Memory("rom"),))
    assert assess(unknown, report).require_scalar().layers[0].weight_spaces == ()
    small = profile_target(tmp_path, memory=(Memory("rom", 5),))
    with pytest.raises(ValueError, match="6 bytes"):
        assess(small, report).require_scalar()
    # The first snapshot remains valid when another file replaces the profile.
    assert assess(fits, report) == check


def test_unsupported_workload_is_visible():
    x = relay.var("x", shape=(1, 3))
    result = assess(K1, describe(tvm.IRModule.from_expr(relay.nn.log_softmax(x))))
    assert "unsupported" in " ".join(result.layers[0].rewrite_blockers)
    assert not result.layers[0].eligible_families
