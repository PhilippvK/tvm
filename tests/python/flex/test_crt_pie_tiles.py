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
        with pytest.raises(ValueError, match="position lanes|channel slices"):
            variant(tmp_path, mod, axis=axis, pack_input="pie_zip")


def test_zip_network_mapping():
    """Track bytes through every register pair used by the emitter."""
    from flex_models.pie_tile import BUTTERFLY, ORDER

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


@pytest.mark.parametrize("scale", ["hoisted", "pie_vector"])
@pytest.mark.parametrize(
    "pack,mode,launch,zero", [(None, "update", 0, -128), ("pie_zip", "initialize", 2, 127)]
)
def test_rescale_cutout(tmp_path, scale, pack, mode, launch, zero):
    mod, x, expected = conv(16, 3, 1, (1, 1, 0, 2), zero, point=19, n=24)
    task, factory = variant(
        tmp_path, mod, launch=launch, mode=mode, pack_input=pack, requantize=scale
    )
    vector = scale == "pie_vector"
    assert task.options["q31"] == "double_mulhsu_v1"
    assert task.options["crt"]["requantize"] == scale
    assert task.private_bytes == 76 + 15 + 144 * 16 + (143 if vector else 0)
    compiled(tmp_path, factory, x, expected, launch)
    asm = esp_assembly(tmp_path, factory)
    assert "mulhsu" in asm and "esp.lp." not in asm
    for op in (
        "esp.vcmp.lt.s32",
        "esp.vsr.s32",
        "esp.vsat.s32",
        "esp.vunzip.16",
        "esp.vunzip.8",
        "esp.vst.128.ip",
    ):
        assert (op in asm) == vector


def test_rescale_rejects_unproven_or_incomplete_tiles(tmp_path):
    from qnn_fixtures import dense_chain

    mod = dense_chain(one_scale=True)[0]
    menu = menu_for(mod)
    impl = option(menu, "positions", 0, fused=False)
    with pytest.raises(ValueError, match="fused"):
        extract(tmp_path, mod, menu, [replace(impl, crt=replace(impl.crt, requantize="hoisted"))])
    for args in [dict(bias_value=1 << 29, scales=np.float32(0.125)), dict(scales=np.float32(0.75))]:
        with pytest.raises(ValueError, match="exact"):
            variant(tmp_path, dense_chain(**args)[0], requantize="hoisted")
    mod = conv(16, 3, 1, (1, 1, 1, 1), 12, n=16)[0]
    with pytest.raises(ValueError, match="16 positions"):
        variant(tmp_path, mod, requantize="pie_vector")
    mod = conv(16, 3, 1, (1, 1, 0, 2), 12, n=17)[0]
    with pytest.raises(ValueError, match="8 channels"):
        variant(tmp_path, mod, requantize="pie_vector")


def test_rescale_scratch_and_single_scale(tmp_path):
    from qnn_fixtures import dense_chain

    mod, x, expected = dense_chain(one_scale=True, reverse=True)
    _, factory = variant(tmp_path, mod, requantize="hoisted")
    compiled(tmp_path, factory, x, expected, 0)
    mod = conv(16, 3, 1, (1, 1, 0, 2), 0, n=16)[0]
    menu = menu_for(mod, limit=2 * (76 + 15 + 16 * 144 + 143) - 1)
    impl = option(menu, "positions", 2)
    with pytest.raises(ValueError, match="scratch"):
        extract(
            tmp_path, mod, menu, [replace(impl, crt=replace(impl.crt, requantize="pie_vector"))]
        )


def test_portable_rescale_all_shifts_and_ties(tmp_path):
    """Check the generated C against the unfused two-round definition."""
    import ctypes
    import subprocess
    from leaf_fixtures import pie_tile

    src = (
        pie_tile.transpose()
        + pie_tile.epilogue(vector=False)
        + pie_tile.epilogue(vector=True)
        + """
void run(int32_t* a,int8_t* d,int b,int m,int s,int z) {
  flex_pie_hoisted16(a,d,2,b,m,s,z);
  flex_pie_vector16(a,d+32,b,m,s,z);
}
"""
    )
    so = tmp_path / "tile.so"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-shared",
            "-fPIC",
            "-Werror",
            "-DTVM_FLEX_REFERENCE_IMPL=1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-x",
            "c",
            "-",
            "-o",
            str(so),
        ],
        input=src,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.run.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int32] * 4
    lib.run.restype = None
    for s in range(1, 22):
        half = 1 << (s - 1)
        for m in (0, 1, 1 << 30, (1 << 30) + 1, 1459272817, (1 << 31) - 1):
            values = np.array(
                [
                    -(1 << 29) + 1,
                    -3,
                    -2,
                    -1,
                    0,
                    1,
                    2,
                    3,
                    (1 << 29) - 1,
                    -2 * half - 1,
                    -2 * half,
                    -2 * half + 1,
                    2 * half - 1,
                    2 * half,
                    2 * half + 1,
                    0,
                ],
                dtype="int64",
            )
            high = (values * m + (1 << 30)) >> 31
            rounded = np.sign(high) * ((np.abs(high) + half) >> s)
            for z in (-128, 0, 127):
                expected = np.clip(rounded + z, -128, 127).astype("int8")
                a = (values - 13).astype("int32")
                d = np.full(49, 31, "int8")
                lib.run(a.ctypes.data, d.ctypes.data, 13, m, s, z)
                np.testing.assert_array_equal(d[:32:2], expected)
                np.testing.assert_array_equal(d[32:48], expected)
                assert np.all(d[1:32:2] == 31) and d[48] == 31


@pytest.mark.parametrize("failure", ["axes", "clamp", "round", "zero"])
def test_proof_checks_entire_store(failure):
    """A safe multiply is insufficient when other parts of the store differ."""
    from types import SimpleNamespace
    from tvm import tir
    from tvm.flex.dispatch.compiler.requantize import HighWord

    bias = tir.decl_buffer((16,), "int32", name="bias")
    p = tir.Var("p", "handle")
    fn = tir.PrimFunc([p], tir.Evaluate(0), buffer_map={p: bias})
    work = SimpleNamespace(
        outputs=[SimpleNamespace(shape=(16, 16))], inputs=[None, SimpleNamespace(shape=(16, 1))]
    )
    offsets = relay.const(np.arange(16, dtype="int32"))
    proof = HighWord(fn, (offsets, None), work, failure != "round")

    def finish(acc, axes):
        i = axes[0 if failure == "axes" else 1]
        x = acc + tir.BufferLoad(bias, [i])
        y = tir.call_intrin("int32", "tir.q_multiply_shift", x, 1 << 30, 31, -7)
        z = 128 if failure == "zero" else -7
        return tir.Cast("int8", tir.max(tir.min(y + z, 127), 0 if failure == "clamp" else -128))

    with pytest.raises(ValueError, match="exact|invariant"):
        proof.position_parameters(finish, 2)


def test_packed_row_pitch_is_part_of_the_transform(monkeypatch):
    from types import SimpleNamespace
    from leaf_fixtures import pie
    from tvm.flex.dispatch.compiler import crt
    from tvm.flex.dispatch.compiler.crt_design import _extras

    transform = next(x for x in pie.transforms() if x.operation == "gather_transpose_i8")
    state = SimpleNamespace(
        profile=SimpleNamespace(catalog=SimpleNamespace(transforms=(transform,)))
    )
    monkeypatch.setattr(crt, "_stage", lambda *args: transform)
    monkeypatch.setitem(_extras.__globals__, "_stage", lambda *args: transform)
    spec = fc.CRTContraction("local", kernel="opaque", pack_input=transform.id)
    g = crt.Geometry(32, 16, 16, 1, 1, 0, False, 16, 16, 0, None, lanes="positions", width=32)
    assert _extras(state, None, g, rescale=False) == (None, None)
    with pytest.raises(ValueError, match="stride"):
        crt._transforms(state, None, spec, g, None)
    with pytest.raises(ValueError, match="stride"):
        replace(transform, panel_stride=7)
