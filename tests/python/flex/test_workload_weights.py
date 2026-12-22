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

"""Exact estimates and reference codecs for immutable, unpacked weights."""

import numpy as np
import pytest

from tvm.flex.workload.weights import (
    analyze_weights,
    constant_id,
    pack_weights,
    unpack_weights,
)


def check(values, **kwargs):
    before = values.tobytes()
    analysis = analyze_weights(values, **kwargs)
    assert analysis.raw_bytes == values.nbytes
    assert analysis.elements == values.size
    result = {c.encoding: c for c in analysis.candidates}
    assert set(result) == {"int4", "clustered", "bitmap"}
    for kind, cost in result.items():
        if not cost.eligible:
            assert cost.reason and cost.stored_bytes is None
            with pytest.raises(ValueError):
                pack_weights(values, kind, **kwargs)
            continue
        packed = pack_weights(values, kind, **kwargs)
        assert tuple(map(len, (packed.values, packed.indices, packed.metadata))) == (
            cost.value_bytes,
            cost.index_bytes,
            cost.metadata_bytes,
        )
        assert cost.stored_bytes == sum(map(len, (packed.values, packed.indices, packed.metadata)))
        assert (cost.stored_bytes >= values.nbytes) == bool(cost.reason)
        restored = unpack_weights(packed)
        assert restored.dtype == values.dtype and restored.shape == values.shape
        assert restored.tobytes() == before
    assert values.tobytes() == before
    return analysis, result


def test_int4_order_tail_and_bounds():
    a = np.array([-8, 7, -1], "int8")
    info, costs = check(a)
    assert info.minimum == -8 and info.maximum == 7
    assert costs["int4"].stored_bytes == 2 and costs["int4"].padding_bits == 4
    assert pack_weights(a, "int4").values == bytes([0x78, 0x0F])
    for v in (np.array([-9], "int8"), np.array([8], "int8"), np.array([2], "uint8")):
        assert not check(v)[1]["int4"].eligible


def test_exact_clusters_and_tails():
    a = np.resize(np.array([-6, 1, 0], "int8"), 23)
    info, costs = check(a)
    assert info.cardinality == 3 and info.real_zeros == info.literal_zeros == 7
    cluster = costs["clustered"]
    assert (cluster.value_bytes, cluster.index_bytes, cluster.metadata_bytes) == (3, 6, 4)
    assert cluster.padding_bits == 2 and cluster.stored_bytes == 13
    single = check(np.zeros(33, "int32"))[1]
    assert single["clustered"].stored_bytes == 8
    assert single["bitmap"].stored_bytes == 5 and single["bitmap"].padding_bits == 7
    dense = check(np.arange(256, dtype="uint8"))[1]
    assert dense["clustered"].stored_bytes == 516 and dense["bitmap"].stored_bytes == 287


def test_affine_zeros_and_dynamic_parameters():
    a = np.array([[2, -3, 0], [1, -3, 0]], dtype="int8")
    info, costs = check(a, zero_point=[2, -3, 1], axis=1)
    assert info.literal_zeros == 2 and info.real_zeros == 3
    bitmap = costs["bitmap"]
    assert (bitmap.value_bytes, bitmap.index_bytes, bitmap.metadata_bytes) == (3, 1, 4)
    assert check(a, zero_point=-3)[1]["bitmap"].metadata_bytes == 2
    dynamic, estimates = check(a, zero_point=None)
    assert dynamic.real_zeros is None and not estimates["bitmap"].eligible
    for zp, axis in ((128, None), ([1, 2], None), ([1, 2], 1), (0.25, None)):
        with pytest.raises(ValueError, match="zero_point|axis"):
            analyze_weights(a, zero_point=zp, axis=axis)


def test_ieee_payloads_preserved():
    a = np.array([0, 0x80000000, 0x7FC00001, 0x7FC00002, 0x7FC00002], "uint32").view("float32")
    info, costs = check(a)
    assert info.cardinality == 4 and info.real_zeros == info.literal_zeros == 2
    assert info.minimum is info.maximum is None
    assert costs["bitmap"].value_bytes == 16  # negative zero must be stored
    assert "NaN" not in info.to_json()
    assert constant_id(a[:1]) != constant_id(a[1:2])


@pytest.mark.parametrize("dtype", ["int8", "int32", "float32"])
def test_empty_scalar_noncontiguous_and_multibyte_codes(dtype):
    for a in (
        np.array(1, dtype),
        np.array([], dtype),
        np.arange(600).reshape(20, 30).T.astype(dtype),
    ):
        check(a)
        assert constant_id(a) == constant_id(a.copy(order="C"))


def test_content_key_distinguishes_dtype_and_shape():
    a = np.arange(6, dtype="int32")
    assert len({constant_id(v) for v in (a, a.view("float32"), a.reshape((2, 3)))}) == 3
    assert constant_id(a.astype(">i4")) == constant_id(a)
    assert constant_id(a[0]) != constant_id(a[:1])
    with pytest.raises(ValueError, match="encoding"):
        pack_weights(a, "bogus")


def test_split_output_channel_bitmap():
    zp = np.arange(6, dtype="int32")
    a = np.broadcast_to(zp.reshape((3, 2)).T[None, ...], (5, 2, 3)).astype("int8")
    analysis, costs = check(a, zero_point=zp, axis=(2, 1))
    assert analysis.real_zeros == a.size and costs["bitmap"].value_bytes == 0
    assert costs["bitmap"].metadata_bytes == 10
    for axis in ((2, 2), (), (1, 4)):
        with pytest.raises(ValueError, match="axis"):
            analyze_weights(a, zero_point=zp, axis=axis)
