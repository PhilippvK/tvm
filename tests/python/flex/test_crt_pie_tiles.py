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

"""Exercise the position-lane input and output transforms on actual CRT cutouts."""

from dataclasses import replace
import json

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc

from crt_fixtures import code, compiled, esp_assembly
from test_crt_qacc import menu_for, option, extract
from test_crt_qnn import choose, conv


def variant(tmp_path, mod, *, launch=0, mode="initialize", axis="positions", **opts):
    menu = menu_for(mod, qacc_reduction=mode, limit=16384)
    impl = option(menu, axis, launch)
    spec = replace(impl.crt, **opts)
    assert type(spec)(**json.loads(spec.to_json())) == spec
    ex = extract(tmp_path, mod, menu, [replace(impl, crt=spec)])
    task, mapping = choose(ex)
    return task, fc.build_crt_candidate(ex, mapping)


@pytest.mark.parametrize(
    "channels,kernel,stride,pad,point,launch",
    [
        (16, 3, 1, (1, 1, 1, 1), -128, 2),
        (32, 3, 2, (0, 0, 1, 1), 17, 0),
        (16, 1, 1, (0, 0, 0, 0), 0, 1),
        (16, 3, 1, (2, 0, 1, 3), -17, 2),
    ],
)
def test_zip_panel(tmp_path, channels, kernel, stride, pad, point, launch):
    mod, x, expected = conv(channels, kernel, stride, pad, -27, point=point, n=17)
    task, factory = variant(tmp_path, mod, launch=launch, pack_input="pie_zip")
    assert task.private_bytes == 76 + 15 + channels * kernel * kernel * 16
    source = code(tmp_path, factory)
    assert "esp.vzip.32" in source and "esp.ld.qacc" not in source
    compiled(tmp_path, factory, x, expected, launch)
    asm = esp_assembly(tmp_path, factory)
    for op in (
        "esp.vld.128.ip",
        "esp.vzip.8",
        "esp.vzip.16",
        "esp.vzip.32",
        "esp.vst.l.64.xp",
        "esp.vst.h.64.xp",
    ):
        assert op in asm
    assert "esp.ld.qacc" not in asm and "esp.lp." not in asm


def test_zip_requires_full_channel_slices_and_position_mapping(tmp_path):
    with pytest.raises(ValueError, match="pack_input"):
        fc.CRTContraction("local", pack_input="unknown")
    with pytest.raises(ValueError, match="pack_input"):
        fc.CRTContraction("local", pack_input="pie_zip")
    for channels, axis in [(16, "channels"), (3, "positions")]:
        mod, _, _ = conv(channels, 3, 1, (1, 1, 1, 1), -13, n=16)
        with pytest.raises(ValueError, match="PIE packing"):
            variant(tmp_path, mod, axis=axis, pack_input="pie_zip")


def test_zip_network_mapping():
    """Track bytes through every register pair used by the emitter."""
    from tvm.flex.intrin.pie_tile import BUTTERFLY, ORDER

    x = np.arange(128, dtype="uint8").reshape(8, 16)
    q = x.copy()
    for width, pairs in BUTTERFLY:
        for i, j in pairs:
            interleaved = np.stack((q[i].reshape(-1, width), q[j].reshape(-1, width)), axis=1)
            q[[i, j]] = interleaved.reshape(2, 16)
    np.testing.assert_array_equal(q[list(ORDER)].reshape(16, 8), x.T)


def test_zip_fresh_dense_tail(tmp_path):
    rng = np.random.default_rng(349)
    x = rng.integers(-128, 128, (33, 32), dtype="int8")
    w = rng.integers(-128, 128, (7, 32), dtype="int8")
    data = relay.var("x", shape=x.shape, dtype="int8")
    mod = tvm.IRModule.from_expr(relay.nn.dense(data, relay.const(w), out_dtype="int32"))
    menu = menu_for(mod, qacc_reduction="initialize")
    impl = option(menu, "positions", 2, fused=False)
    spec = replace(impl.crt, pack_input="pie_zip")
    ex = extract(tmp_path, mod, menu, [replace(impl, crt=spec)])
    task, mapping = choose(ex)
    assert task.options["crt"] == spec.to_dict()
    expected = x.astype("int32") @ w.astype("int32").T
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)
