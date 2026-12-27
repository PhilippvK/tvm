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

"""Numerical and replay guards for optional signed QNN on C/AOT CRT."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc

from qnn_fixtures import COVER, DOUBLE, FUSE, dense_chain
from crt_fixtures import K16, code, extract, rows, widths


def crt(method="local", launch=2, kernel=K16, fused=True):
    return fc.Implementation(
        qnn="direct", crt=fc.CRTContraction(method, launch, kernel), fuse=FUSE if fused else None
    )


def graph(tmp_path, mod, impl):
    return extract(tmp_path, mod, {"call0": [impl]}, pass_config=DOUBLE)


def choose(ex):
    result = {name: group[0].id for name, group in rows(ex).items()}
    (task,) = [t for t in ex.study.tasks if "crt" in t.options]
    n = 3 if "fusion" in task.options else 1
    result.update({k: task.id for k in COVER[:n]})
    return task, result


def test_qnn_fixed_replay(tmp_path):
    mod, _, _ = dense_chain()
    ex = graph(tmp_path, mod, crt())
    task, mapping = choose(ex)
    assert not task.canonicalize and task.options["direct_qnn"]["correction"] == "offline"
    assert task.options["fusion"]["kind"] == FUSE
    assert task.options["fusion"]["double_rounding"]
    assert task.private_bytes == 31 and task.execution.cpu_ids == (0, 1)
    assert not task.use_meta_schedule and task.kernel.id == K16
    factory = fc.build_crt_candidate(ex, mapping)
    (invocation,) = factory.flex_manifest.invocations
    assert tuple(invocation.covered) == COVER
    text = code(tmp_path, factory)
    assert widths(text) == [2] and "esp.vmulas.s8.xacc" in text
    assert "TVMBackendAllocWorkspace" not in text
    with pytest.raises(ValueError, match="fused|inconsistent"):
        fc.build_crt_candidate(ex, {**mapping, "call2": rows(ex)["call2"][0].id})


def test_qnn_requires_explicit_choice(tmp_path):
    mod, _, _ = dense_chain()
    with pytest.raises(ValueError, match="direct QNN"):
        graph(tmp_path, mod, fc.Implementation(crt=fc.CRTContraction("local", 2, K16)))
    with pytest.raises(ValueError):
        replace(crt(), qnn=None)
    with pytest.raises(ValueError, match="exclusive"):
        graph(tmp_path, dense_chain(expose="input")[0], crt())
    with pytest.raises(ValueError, match="constant bias"):
        graph(tmp_path, dense_chain(dynamic_bias=True)[0], crt())
    with pytest.raises(ValueError, match="overflow"):
        graph(tmp_path, dense_chain(bias_value=2 ** 31 - 1)[0], crt())


def test_asymmetric_weights_need_another_contract(tmp_path):
    x = relay.var("x", shape=(3, 16), dtype="int8")
    c = relay.const
    y = relay.qnn.op.dense(
        x,
        c(np.ones((4, 16), dtype="int8")),
        c(-128),
        c(1),
        c(0.5),
        c(0.25),
        units=4,
        out_dtype="int32",
    )
    with pytest.raises(ValueError, match="symmetric"):
        graph(tmp_path, tvm.IRModule.from_expr(y), crt(fused=False))


def compiled(tmp_path, factory, x, expected, launch):
    """Run the actual packed C entry with reversed worker order, two input alignments and guards."""
    import subprocess
    import tarfile

    source = code(tmp_path, factory)
    assert widths(source) == ([launch] if launch else [])
    files = []
    with tarfile.open(tmp_path / "model.tar") as model:
        for member in model:
            if "codegen/host/src/" in member.name and member.name.endswith(".c"):
                path = tmp_path / member.name.split("/")[-1]
                path.write_bytes(model.extractfile(member).read())
                files.append(path)
    driver = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <tvm/runtime/c_backend_api.h>
int tvmgen_default_run(TVMValue*,int*,int,TVMValue*,int*,void*);
static int launches;
int TVMBackendParallelLaunch(FTVMParallelLambda f,void* data,int n) {
  TVMParallelGroupEnv env={.num_task=n};
  launches += n;
  for (int id=n-1;id>=0;--id) if (f(id,&env,data)) return -1;
  return 0;
}
int main(void) {
  _Alignas(16) int8_t src[IN_BYTES+16],dst[OUT_BYTES+32];
  int64_t in_shape[]={IN_SHAPE}, out_shape[]={OUT_SHAPE};
  for (int off=0;off<=1;++off) {
    memset(dst,0x55,sizeof dst);
    if(fread(src+off,1,IN_BYTES,stdin)!=IN_BYTES) return 1;
    DLTensor input={src+off,{kDLCPU,0},RANK,{kDLInt,8,1},in_shape,0,0};
    DLTensor output={dst+16,{kDLCPU,0},RANK,{kDLInt,OUT_BITS,1},out_shape,0,0};
    TVMValue args[]={{.v_handle=&input},{.v_handle=&output}},out;
    int types[]={kTVMDLTensorHandle,kTVMDLTensorHandle},type;
    launches=0;
    if(tvmgen_default_run(args,types,2,&out,&type,NULL) || launches!=LAUNCH) return 2;
    for(int i=0;i<16;++i) if(dst[i]!=0x55 || dst[16+OUT_BYTES+i]!=0x55) return 3;
    if(fwrite(dst+16,1,OUT_BYTES,stdout)!=OUT_BYTES) return 4;
  }
  return 0;
}
"""
    binary = tmp_path / "run"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c11",
            "-fno-strict-aliasing",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-Werror=incompatible-pointer-types",
            "-DTVM_FLEX_PIE_PORTABLE_TEST=1",
            "-DIN_SHAPE=" + ",".join(map(str, x.shape)),
            "-DOUT_SHAPE=" + ",".join(map(str, expected.shape)),
            f"-DIN_BYTES={x.nbytes}",
            f"-DOUT_BYTES={expected.nbytes}",
            f"-DOUT_BITS={expected.dtype.itemsize*8}",
            f"-DRANK={x.ndim}",
            f"-DLAUNCH={launch}",
            "-I",
            tvm.micro.get_standalone_crt_dir() + "/include",
            *files,
            "-x",
            "c",
            "-",
            "-o",
            binary,
        ],
        input=driver,
        text=True,
        check=True,
    )
    data = subprocess.run(
        [binary], input=x.tobytes() * 2, stdout=subprocess.PIPE, check=True
    ).stdout
    assert len(data) == expected.nbytes * 2
    for actual in np.frombuffer(data, dtype=expected.dtype).reshape(2, *expected.shape):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "one_scale,reverse,launch", [(False, False, 2), (True, True, 0), (False, True, 1)]
)
def test_dense_negative_ties_saturate(tmp_path, one_scale, reverse, launch):
    mod, x, expected = dense_chain(one_scale=one_scale, reverse=reverse)
    assert expected.min() == -128 and expected.max() == 127
    ex = graph(tmp_path, mod, crt(launch=launch))
    _, mapping = choose(ex)
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, launch)


def conv(channels, kernel, stride, pad, output_point, *, point=-128, split=False):
    """Signed inputs, true zero at spatial edges, per-channel multipliers."""
    from qnn_fixtures import requantize_reference

    rng = np.random.default_rng(273)
    x = rng.integers(-128, 128, size=(1, 5, 7, channels), dtype="int8")
    n = 7
    w = rng.integers(-128, 128, size=(kernel, kernel, channels, n), dtype="int8")
    bias = rng.integers(-12345, 12345, size=n, dtype="int32")
    scale = np.array([0.001, 0.012, 0.0007, 0.000981, 0.002, 0.0003, 0.005], dtype="float32")
    c = relay.const
    data = relay.var("x", shape=x.shape, dtype="int8")
    raw = relay.qnn.op.conv2d(
        data,
        c(w),
        c(point),
        c(0),
        c(1.0),
        c(scale),
        kernel_size=(kernel, kernel),
        channels=n,
        data_layout="NHWC",
        kernel_layout="HWIO",
        padding=pad,
        strides=(stride, stride),
        out_dtype="int32",
    )
    y = relay.qnn.op.requantize(
        relay.nn.bias_add(raw, c(bias), axis=3),
        c(scale),
        c(0),
        c(1.0),
        c(output_point),
        axis=3,
        out_dtype="int8",
    )
    # Independent reference excludes invalid taps after widening and centering.
    top, left, bottom, right = pad
    centered = np.pad(x.astype("int64") - point, ((0, 0), (top, bottom), (left, right), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(centered, (kernel, kernel), axis=(1, 2))
    acc = np.einsum("byxcij,ijco->byxo", view[:, ::stride, ::stride], w.astype("int64"))
    expected = (
        acc.astype("int32") if split else requantize_reference(acc + bias, scale, output_point)
    )
    return tvm.IRModule.from_expr(raw if split else y), x, expected


@pytest.mark.parametrize(
    "channels,kernel,stride,pad,zero,method,point,split",
    [
        (16, 1, 2, (0, 0, 0, 0), -17, "direct", -128, False),
        (32, 1, 2, (0, 0, 0, 0), 38, "direct", -128, False),
        (3, 3, 1, (1, 1, 1, 1), -128, "local", -128, False),
        (16, 3, 2, (0, 0, 1, 1), -128, "local", -128, False),
        (16, 3, 1, (1, 1, 1, 1), -128, "direct", -128, False),
        (16, 3, 1, (1, 1, 1, 1), 17, "direct", 0, False),
        (3, 3, 1, (1, 1, 1, 1), 0, "local", 17, True),
        (16, 1, 2, (0, 0, 0, 0), 0, "direct", 0, True),
    ],
)
def test_signed_convolution(tmp_path, channels, kernel, stride, pad, zero, method, point, split):
    from tvm.flex.dispatch import Resources

    mod, x, expected = conv(channels, kernel, stride, pad, zero, point=point, split=split)
    ex = extract(
        tmp_path,
        mod,
        {"call0": [crt(method, fused=not split)]},
        pass_config=DOUBLE,
        resources=Resources("crt", 2, 1024, {"all": (0, 1)}, True),
    )
    _, mapping = choose(ex)
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)


def test_qnn_pie_menu_is_opt_in():
    from tvm.driver import flex

    mod, _, _ = conv(3, 3, 1, (1, 1, 1, 1), -128)
    report = flex.describe(flex.Model(mod, {}))
    assert not fc.pie_menu(report, workers=2, scratch_bytes=2048).per_call
    menu = fc.pie_menu(report, workers=2, scratch_bytes=2048, direct_qnn=True, packed_controls=True)
    (key,) = menu.per_call
    choices = menu.per_call[key]
    assert len(choices) == 12 and all(i.qnn == "direct" and not i.fuse for i in choices)
    assert len(menu.points) == 72
    for point in menu.points:
        if point.method == "direct" and point.mode != "c":
            assert point.reason == "channel"
    assert all(c.crt.pack_weights for c in choices if c.crt.method == "direct")
    assert all(c.crt.pack_weights is None for c in choices if c.crt.method == "local")
    with pytest.raises(ValueError):
        fc.pie_menu(report, direct_qnn="no")
    with pytest.raises(ValueError):
        fc.pie_menu(report, packed_controls=1)


@pytest.mark.parametrize(
    "channels,kernel,stride,pad",
    [(3, 3, 1, (1, 1, 1, 1)), (16, 3, 2, (0, 0, 1, 1)), (16, 1, 2, (0, 0, 0, 0))],
)
def test_shared_weight_rows(tmp_path, channels, kernel, stride, pad):
    from tvm.flex.dispatch import Resources

    mod, x, expected = conv(channels, kernel, stride, pad, -17)
    scalar = fc.CRTContraction("direct", 2, None, pack_weights=True)
    assert "pack_weights" not in fc.CRTContraction("direct").to_dict()
    assert fc.CRTContraction(**scalar.to_dict()) == scalar
    with pytest.raises(ValueError):
        fc.CRTContraction("local", 2, None, pack_weights=True)
    with pytest.raises(ValueError):
        fc.CRTContraction("direct", 2, K16, pack_weights=True)
    control = replace(crt(), crt=scalar)
    packed = []
    for impl in (control, crt()):
        ex = extract(
            tmp_path,
            mod,
            {"call0": [impl]},
            pass_config=DOUBLE,
            resources=Resources("crt", 2, 2048, {"all": (0, 1)}, True),
        )
        task, mapping = choose(ex)
        key = next((link.variant, "call0") for link in ex.links if link.task == task.id)
        weights = ex._primitives[key].arguments[1].data.numpy()
        packed.append(weights)
        assert not weights[:, channels * kernel ** 2 :].any()
        assert bool(task.private_bytes) == (impl.crt.method == "local")
        compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)
    np.testing.assert_array_equal(*packed)


def test_qnn_selected_replay(tmp_path):
    """Use a synthetic cost solely to exercise measured-plan replay."""
    mod, x, expected = dense_chain()
    ex = graph(tmp_path, mod, crt())
    task, _ = choose(ex)
    obs = fc.observe(ex, task.id, correct=True, launch_ok=True, run_secs=[1e-5])
    selected = fc.select_graph(ex, [obs])
    plan = fc.GraphSelection.from_json(selected.to_json())
    assert plan.total_us == pytest.approx(10.0)
    assert plan.calls["call0"].crt == crt().crt
    assert plan.peak_bytes >= 2 * task.private_bytes
    compiled(tmp_path, fc.build(ex, plan), x, expected, 2)


def test_qnn_changed_constant_rejected(tmp_path):
    """Cover both the padded weight tail and every lifted epilogue constant."""
    ex = graph(tmp_path, dense_chain()[0], crt())
    task, mapping = choose(ex)
    key = next((link.variant, "call0") for link in ex.links if link.task == task.id)
    p = ex._primitives[key]
    updated = 0
    for i, operand in enumerate(p.arguments):
        if not isinstance(operand, relay.Constant):
            continue
        corrupted = operand.data.numpy().copy()
        corrupted.reshape(-1).view("uint8")[-1] ^= 1
        args = (*p.arguments[:i], relay.const(corrupted), *p.arguments[i + 1 :])
        bad = replace(ex, _primitives={**ex._primitives, key: replace(p, arguments=args)})
        with pytest.raises(ValueError, match="stale CRT QNN operands"):
            fc.build_crt_candidate(bad, mapping)
        updated += 1
    assert updated >= 4


def test_qnn_stale_rounding(tmp_path):
    ex = graph(tmp_path, dense_chain()[0], crt())
    _, mapping = choose(ex)
    bad = replace(ex, config={**ex.config, "tir.tflite_double_rounding": False})
    with pytest.raises(ValueError, match="stale source mapping"):
        fc.build_crt_candidate(bad, mapping)


@pytest.mark.parametrize("method,kernel", [("local", K16), ("direct", None)])
def test_depthwise_signed_border(tmp_path, method, kernel):
    """The CRT also accepts a depthwise descriptor. Each row uses its own input channel."""
    from qnn_fixtures import requantize_reference

    x = (np.arange(180) % 97 - 53).astype("int8").reshape(1, 5, 6, 6)
    w = (np.arange(54) % 11 - 5).astype("int8").reshape(3, 3, 6, 1)
    bias = np.arange(6, dtype="int32") - 3
    scale = np.array([0.04, 0.03, 0.02, 0.05, 0.09, 0.06], dtype="float32")
    data = relay.var("x", shape=x.shape, dtype="int8")
    c = relay.const
    raw = relay.qnn.op.conv2d(
        data,
        c(w),
        c(-64),
        c(0),
        c(1.0),
        c(scale),
        kernel_size=(3, 3),
        channels=6,
        groups=6,
        data_layout="NHWC",
        kernel_layout="HWOI",
        padding=(0, 1, 2, 1),
        out_dtype="int32",
    )
    result = relay.qnn.op.requantize(
        relay.nn.bias_add(raw, c(bias), axis=3),
        c(scale),
        c(0),
        c(1.0),
        c(5),
        axis=3,
        out_dtype="int8",
    )
    centered = np.pad(x.astype("int64") + 64, ((0, 0), (0, 2), (1, 1), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(centered, (3, 3), axis=(1, 2))
    acc = np.einsum("byxcij,ijc->byxc", view, w[..., 0].astype("int64"))
    expected = requantize_reference(acc + bias, scale, 5)
    ex = graph(tmp_path, tvm.IRModule.from_expr(result), crt(method, kernel=kernel))
    _, mapping = choose(ex)
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)
