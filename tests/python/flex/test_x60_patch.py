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

"""Spatial panel contracts are separate from direct dense and pointwise matches."""
from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc, Resources
from leaf_fixtures import x60

ALL = tuple(range(8))
SUB = ALL[:4]


def example(
    tmp_path,
    *,
    family="rvv",
    mode="local",
    h=8,
    channels=16,
    n=16,
    kh=3,
    stride=1,
    order="HWI",
    cpus=SUB,
    widths=ALL,
    budget=1 << 20,
    entry_name=None,
    layer="call0",
    bias_zp=0,
    mode_search=False,
    deploy=True,
    layout=None,
    tail=None,
    rounding=False,
    independent=False,
    padding=None,
    dilation=(1, 1),
    activation_zp=-17,
    source_layout="NHWC",
):
    p = x60.Panel(family, 4, 16, 2)
    entry = x60.kernel(p, 1)
    profile = tmp_path / "patch.json"
    profile.write_text(x60.profile("muse_pi_pro", [entry]).to_json())
    target = f"llvm -device=flex_cpu -profile={profile} -intrinsics={family} -mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v,+zvl256b -num-cores=8 -flex-rvv-vlen=256 -opt-level=3"
    image_shape = (1, h, h, channels) if source_layout == "NHWC" else (1, channels, h, h)
    x = relay.var("image", shape=image_shape, dtype="int8")
    w = np.arange(kh * kh * channels * n).astype("int8").reshape(kh, kh, channels, n)
    pad = (kh - 1) // 2
    op = relay.qnn.op.conv2d(
        x,
        relay.const(w),
        relay.const(activation_zp, "int32"),
        relay.const(bias_zp, "int32"),
        relay.const(0.5, "float32"),
        relay.const(0.1, "float32"),
        channels=n,
        kernel_size=(kh, kh),
        padding=padding if padding is not None else (pad, pad, pad, pad),
        dilation=dilation,
        strides=(stride, stride),
        data_layout=source_layout,
        kernel_layout="HWIO",
        out_layout="NHWC" if source_layout != "NHWC" else "",
        out_dtype="int32",
    )
    if tail:
        op = quantized_tail(op, tail, n)
    mod = tvm.IRModule.from_expr(relay.Function(relay.analysis.free_vars(op), op))
    if rounding:
        mod = mod.with_attr("tir.tflite_double_rounding", True)
    if layout:
        from tvm.driver import flex
        from tvm.flex.dispatch import conv_layout

        checked = flex.assess(flex.Model(mod, {}), target)
        work = checked.report.workloads[checked.report.occurrences[0].workload_id]
        layout = conv_layout(work, *layout)
    contract = fc.PatchPanel(entry_name or entry.id, mode, order, layout)
    choices = (
        dict(
            per_call={layer: [fc.Implementation(patch=contract, cpu_ids=cpus)]},
            affinity_timing="inclusive",
        )
        if independent
        else dict(
            patch_panels={layer: contract},
            call_cpu_ids={"call0": cpus} if deploy else None,
        )
    )
    return (
        fc.extract(
            mod,
            target,
            numerical="i8-exact",
            protocol="spatial",
            toolchain="llvm22",
            resources=Resources("native", 8, budget, {"all": ALL, "ime": SUB}, True),
            deployment=fc.CPUDeployment(
                {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes={i: 32 for i in widths}
            )
            if deploy
            else None,
            tune_panels=mode_search,
            **choices,
        ),
        p,
        w,
    )


@pytest.mark.parametrize(
    "family,mode,order",
    [
        ("rvv", "local", "HWI"),
        ("ime1", "local", "HWI"),
        ("rvv", "global", "IHW"),
        ("ime1", "global", "HWI"),
    ],
)
def test_patch_build_and_replay(tmp_path, family, mode, order):
    ex, p, w = example(tmp_path, family=family, mode=mode, order=order)
    (t,) = ex.study.tasks
    assert t.kernel.id == x60.kernel(p).id and t.execution.cpu_ids == SUB
    assert not t.use_meta_schedule and t.packing == "im2col"
    assert t.scratch_bytes == (64 * 144 if mode == "global" else 0)
    assert t.private_bytes == 4 * 144 * ((mode == "local") + (family == "ime1"))
    factory = fc.build_default(ex)
    manifest = factory.flex_manifest
    (inv,) = manifest.invocations
    (prim,) = factory.function_metadata[inv.symbol].tir_primfuncs.values()
    assert tuple(map(int, prim.attrs["tir.cpu_affinity"])) == SUB
    assert p.symbol in prim.script()
    assert "runtime.BindCPUGroup" in factory.get_lib().get_source("ll")
    assert set(factory.flex_objects) == {"x60"}
    assert fc.build_default(ex, replay=manifest).flex_manifest == manifest
    params = list(factory.get_params().values())
    corr = next(x.numpy() for x in params if x.dtype == "int32")
    packed = next(x.numpy() for x in params if x.dtype == "int8")
    matrix = w.transpose(*(list(map("HWIO".index, "O" + order)))).reshape(16, -1)
    np.testing.assert_array_equal(corr, 17 * matrix.sum(axis=1))
    np.testing.assert_array_equal(packed, matrix.reshape(1, 16, -1, p.step).transpose(0, 2, 1, 3))


def test_stride_two_projection(tmp_path):
    ex, p, _ = example(tmp_path, kh=1, stride=2, family="ime1")
    assert p.symbol in fc.build_default(ex).get_lib().get_source("ll")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"entry_name": "other"},
        {"bias_zp": 1},
        {"order": "HHW"},
        {"family": "ime1", "cpus": ALL},
        {"layer": "call999"},
        {"mode_search": True},
        {"widths": SUB},
        {"budget": 30},
        {"channels": 3, "kh": 1},
        {"n": 18},
        {"h": 2},
        {"deploy": False},
        {"mode": "all"},
    ],
)
def test_reject_ineligible_patch(tmp_path, kwargs):
    with pytest.raises(ValueError):
        ex, *_ = example(tmp_path, **kwargs)
        fc.build_default(ex)


def test_stale_correction_and_schedule(tmp_path):
    ex, p, _ = example(tmp_path)
    (key,) = ex._primitives
    old = ex._primitives[key]
    new = replace(old, arguments=(*old.arguments[:2], relay.const(np.zeros(16, "int32"))))
    with pytest.raises(ValueError, match="stale"):
        fc.build_default(replace(ex, _primitives={key: new}))
    other, *_ = example(tmp_path, mode="global")
    with pytest.raises(ValueError, match="stale|changed"):
        fc.build_default(ex, replay=fc.build_default(other).flex_manifest)


@pytest.mark.parametrize("data,kernel", [("NHWC", "HWOI"), ("NCHW", "OHWI")])
def test_layout_view(tmp_path, data, kernel):
    ex, _, _ = example(tmp_path, layout=(data, kernel, "NHWC"), order="IHW")
    f = fc.build_default(ex)
    assert len(f.flex_manifest.invocations) == (2 if data == "NCHW" else 1)
    assert ex.study.tasks[0].layout.kernel == kernel


def host_module(tmp_path, p, prim):
    import subprocess

    prim = prim.without_attr("tir.cpu_affinity").with_attr("global_symbol", "check_patch")
    mod = tvm.build(tvm.IRModule({"check_patch": prim}), target="llvm")
    # Use distinct input address calculations for the two panel ABIs.
    code = """
    #include <stdint.h>
    void PACK(const int8_t *a, int8_t *b, int64_t k) {
        for(int i=0;i<4;i++) for(int r=0;r<k;r++)
            b[(r/8*4+i)*8+r%8]=a[i*k+r];
    }
    void PANEL(const int8_t *a, const int8_t *b,int32_t *y,int64_t k,int64_t ldc) {
        for(int i=0;i<4;i++) for(int j=0;j<16;j++) {
            int32_t sum=0;
            for(int r=0;r<k;r++) {
                int lhs=STEP==1 ? i*k+r : (r/8*4+i)*8+r%8;
                int rhs=(r/STEP*16+j)*STEP+r%STEP;
                sum+=a[lhs]*b[rhs];
            }
            y[i*ldc+j]=sum;
        }
    }
    """
    code = code.replace("PANEL", p.symbol).replace("PACK", p.pack_symbol or "unused_pack")
    src = tmp_path / "test.c"
    src.write_text(code.replace("STEP", str(p.step)))
    obj = tmp_path / "test.o"
    subprocess.run(
        [x60._llvm_tool("clang"), "-O2", "-fPIC", "-c", str(src), "-o", str(obj)], check=True
    )
    lib = tmp_path / "host.so"
    mod.export_library(str(lib), addons=[str(obj)])
    return tvm.runtime.load_module(str(lib))


@pytest.mark.parametrize(
    "family,mode,channels,order,layout,stride",
    [
        ("rvv", "global", 16, "HWI", None, 1),
        ("rvv", "local", 16, "IHW", ("NCHW", "OHWI", "NHWC"), 2),
        ("ime1", "local", 3, "HWI", None, 1),
        ("ime1", "global", 16, "IHW", ("NHWC", "HWOI", "NHWC"), 2),
    ],
)
def test_host_panel_abi(tmp_path, family, mode, channels, order, layout, stride):
    """Run the actual gather, compensation and row partition against a C ABI oracle.

    The host cannot execute X60 instructions. Only the two external symbols
    are replaced, and host execution uses its ordinary unpinned worker pool.
    """
    from tvm.flex.dispatch.compiler.patch_panel import lower

    ex, p, w = example(
        tmp_path,
        family=family,
        mode=mode,
        channels=channels,
        order=order,
        layout=layout,
        stride=stride,
    )
    (task,) = ex.study.tasks
    original = ex.tasks[task.id].dispatched[0]
    prim = lower(ex, task, original, SUB)["main"]
    module = host_module(tmp_path, p, prim)
    (primitive,) = ex._primitives.values()
    packed, corr = [val.data.numpy() for val in primitive.arguments[1:]]
    rng = np.random.default_rng(451)
    image = rng.integers(-128, 128, (1, 8, 8, channels), dtype="int8")
    centered = np.pad(image.astype("int64") + 17, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(centered, (3, 3), axis=(1, 2))
    expected = np.einsum("byxihw,hwio->byxo", windows[:, ::stride, ::stride], w.astype("int64"))
    physical = image.transpose(0, 3, 1, 2).copy() if layout and layout[0] == "NCHW" else image
    result = tvm.nd.empty(expected.shape, "int32")
    module["check_patch"](*map(tvm.nd.array, (physical, packed, corr)), result)
    np.testing.assert_array_equal(result.numpy(), expected)


def quantized_tail(x, kind, n):
    param = (
        relay.var("bias", shape=(n,), dtype="int32")
        if kind == "variable"
        else relay.const(np.arange(n, dtype="int32") - 3)
    )
    bias = relay.nn.bias_add(x, param, axis=3)
    scales = np.linspace(0.002, 0.047, n, dtype="float32")
    if kind == "scalar":
        scales = np.float32(0.035)
    out = relay.qnn.op.requantize(
        bias,
        relay.const(scales),
        relay.const(0, "int32"),
        relay.const(0.25, "float32"),
        relay.const(-7, "int32"),
        axis=3,
        out_dtype="int8",
    )
    if kind in ("tap_conv", "tap_bias"):
        return relay.Tuple([out, x if kind == "tap_conv" else bias])
    if kind == "branch":
        return relay.Tuple([out, relay.add(bias, relay.const(1, "int32"))])
    return relay.clip(out, -7, 127)


@pytest.mark.parametrize("family", ["ime1", "rvv"])
def test_opt_in_patch_epilogue(tmp_path, family):
    ex, p, _ = example(tmp_path, family=family, tail="ordinary", rounding=True)
    ref = fc.build_default(ex).flex_manifest
    assert len(ref.invocations) == 4 and "epilogue" not in ref.to_json()
    factory = fc.build_default(ex, patch_epilogue="call0")
    manifest = factory.flex_manifest
    conv, clip = manifest.invocations
    assert conv.call == "call0" and clip.call == "call3" and clip.inputs[0].source == "call2"
    assert (conv.epilogue.bias, conv.epilogue.requantize) == ("call1", "call2")
    assert conv.epilogue.private_bytes == p.m * 16 * 4
    assert len(conv.inputs) == 8 and conv.code != ref.invocations[0].code
    assert clip.code == ref.invocations[-1].code and clip.epilogue is None
    (prim,) = factory.function_metadata[conv.symbol].tir_primfuncs.values()
    assert tuple(map(int, prim.attrs["tir.cpu_affinity"])) == SUB
    # Factory metadata is after the late double-rounding pass.
    assert p.symbol in prim.script() and "q_multiply_shift_per_axis" not in prim.script()
    assert prim.buffer_map[prim.params[-1]].dtype == "int8"
    saved = fc.Manifest.from_json(manifest.to_json())
    assert fc.build_default(ex, patch_epilogue="call0", replay=saved).flex_manifest == manifest
    assert fc.build_default(ex, replay=ref).flex_manifest == ref
    with pytest.raises(ValueError, match="epilogue"):
        fc.build_default(ex, replay=manifest)
    with pytest.raises(ValueError, match="epilogue"):
        fc.build_default(ex, patch_epilogue="call0", replay=ref)
    with pytest.raises(ValueError, match="duplicated"):
        replace(
            manifest,
            invocations=(replace(conv, epilogue=replace(conv.epilogue, bias="call3")), clip),
        )
    with pytest.raises(ValueError, match="changed|stale"):
        stale = replace(manifest, invocations=(replace(conv, code="old"), clip))
        fc.build_default(ex, patch_epilogue="call0", replay=stale)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"tail": "tap_conv"}, "exclusive"),
        ({"tail": "tap_bias"}, "exclusive"),
        ({"tail": "variable"}, "constant"),
        ({"tail": "branch"}, "exclusive"),
        ({"tail": "scalar"}, "per-axis"),
        ({"tail": None}, "exclusive"),
        ({"rounding": False}, "rounding"),
        ({"mode": "global"}, "local"),
        ({"budget": 4 * 4 * 144 * 2}, "scratch"),
    ],
)
def test_patch_epilogue_guard(tmp_path, changes, reason):
    args = dict(family="ime1", tail="ordinary", rounding=True)
    args.update(changes)
    ex, _, _ = example(tmp_path, **args)
    assert fc.build_default(ex).flex_manifest
    with pytest.raises(ValueError, match=reason):
        fc.build_default(ex, patch_epilogue="call0")


def test_epilogue_needs_preserved_id(tmp_path):
    ex, _, _ = example(tmp_path, family="ime1", tail="ordinary", rounding=True)
    for value in (True, "call1", "call999"):
        with pytest.raises(ValueError, match="preserved|patch"):
            fc.build_default(ex, patch_epilogue=value)


@pytest.mark.parametrize("family", ["ime1", "rvv"])
def test_epilogue_tflite_ties_and_saturation(tmp_path, monkeypatch, family):
    """Run the actual TIR over two N tiles with the host panel ABI oracle."""
    import json
    from tvm.flex.dispatch.compiler import patch_panel

    captured = []
    program = patch_panel.program

    def capture(*args, **kwargs):
        prim = program(*args, **kwargs)
        if kwargs.get("finish"):
            captured.append(prim)
        return prim

    monkeypatch.setattr(patch_panel, "program", capture)
    ex, p, w = example(tmp_path, family=family, n=32, tail="ordinary", rounding=True)
    fac = fc.build_default(ex, patch_epilogue="call0")
    (prim,) = captured
    assert "q_multiply_shift_per_axis" in prim.script()
    with tvm.transform.PassContext(config=dict(ex.config)):
        module = host_module(tmp_path, p, prim)
    # Use the graph's actual packed weights, correction, bias, zero point and Q31 operands.
    graph = json.loads(fac.get_graph_json())
    nodes = graph["nodes"]
    conv = next(n for n in nodes if n["op"] == "tvm_op")
    arguments = [fac.get_params()[nodes[i]["name"]] for i, _, _ in conv["inputs"][1:]]
    _, _, bias, zp, mult, left, right = [v.numpy() for v in arguments]
    assert not left.any() and (right > 0).all()
    rng = np.random.default_rng(451)
    image = rng.integers(-19, -14, (1, 8, 8, 16), dtype="int8")
    centered = np.pad(image.astype("int64") + 17, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(centered, (3, 3), axis=(1, 2))
    sums = np.einsum("byxihw,hwio->byxo", windows, w.astype("int64"))
    product = (sums + bias) * mult
    high = (product + 2 ** 30) >> 31
    rounded = np.sign(high) * ((np.abs(high) + (1 << (right - 1))) >> right)
    expected = np.clip(rounded + zp, -128, 127).astype("int8")
    once = np.clip(
        ((product + (1 << (30 + right.astype("int64")))) >> (31 + right)) + zp, -128, 127
    )
    assert np.count_nonzero(expected != once) > 0
    assert expected.min() == -128 and expected.max() == 127
    result = tvm.nd.empty(expected.shape, "int8")
    module["check_patch"](tvm.nd.array(image), *arguments, result)
    np.testing.assert_array_equal(result.numpy(), expected)
