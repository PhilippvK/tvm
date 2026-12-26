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

"""Independent CRT choices for signed dense, ordinary, pointwise and depthwise rows."""

import ctypes
from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import Resources
from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.compiler.routing import layers
from tvm.flex.intrin import pie
from tvm.relay.backend import Runtime, Executor

K16 = "pie_i8_dot16"
K48 = "pie_i8_sw32_k48"


def network(first="regular", second=False, channels=5, dtype="int8", rows=5):
    def weight(*shape):
        raw = np.arange(np.prod(shape), dtype="int64") - 42
        return relay.const(raw.astype(dtype).reshape(shape))

    if first == "dense":
        x = relay.var("x", shape=(rows, channels), dtype=dtype)
        y = relay.nn.dense(x, weight(7, channels), out_dtype="int32")
    else:
        x = relay.var("x", shape=(1, rows, 7, channels), dtype=dtype)
        if first == "depthwise":
            y = relay.nn.conv2d(
                x,
                weight(3, 3, channels, 1),
                groups=channels,
                channels=channels,
                kernel_size=(3, 3),
                data_layout="NHWC",
                kernel_layout="HWOI",
                padding=(0, 1, 2, 1),
                out_dtype="int32",
            )
        elif first == "pointwise":
            y = relay.nn.conv2d(
                x,
                weight(1, 1, channels, 7),
                data_layout="NHWC",
                kernel_layout="HWIO",
                out_dtype="int32",
            )
        else:
            y = relay.nn.conv2d(
                x,
                weight(3, 3, channels, 7),
                data_layout="NHWC",
                kernel_layout="HWIO",
                strides=(1, 2),
                padding=(1, 0, 0, 2),
                out_dtype="int32",
            )
        if second:
            y = relay.nn.conv2d(
                relay.cast(y, "int8"),
                weight(3, 3, 7, 1),
                groups=7,
                channels=7,
                kernel_size=(3, 3),
                data_layout="NHWC",
                kernel_layout="HWOI",
                padding=(0, 1, 2, 1),
                out_dtype="int32",
            )
    return tvm.IRModule.from_expr(y)


def variant(n, method="direct", kernel=None):
    return fc.Implementation(crt=fc.CRTContraction(method, n, kernel))


def extract(tmp_path, mod, options, *, workers=2, **override):
    path = tmp_path / "p4.json"
    entries = [v.entry for v in pie.choices(48) if v.entry]
    path.write_text(pie.profile(entries, workers=workers).to_json())
    target = f"c -device=flex_cpu -profile={path} -intrinsics=pie -num-cores={workers}"
    res = (
        Resources("crt", 2, 128, {"all": (0, 1)}, True)
        if workers == 2
        else Resources("crt", 1, 128)
    )
    kw = dict(
        numerical="signed-int8-acc32",
        toolchain="esp-gcc",
        protocol="p4-test",
        per_call=options,
        resources=res,
        runtime=Runtime("crt", {"system-lib": True}),
        executor=Executor("aot"),
    )
    return fc.extract(mod, target, **{**kw, **override})


def rows(ex):
    return {
        call.id: [t for _, _, t in opts if not t.use_meta_schedule]
        for call, _, opts in layers(ex.assessment.report, ex.study)
    }


def code(tmp_path, factory):
    path = tmp_path / "model.tar"
    tvm.micro.export_model_library_format(factory, str(path))
    with tarfile.open(path) as a:
        return "\n".join(
            a.extractfile(p).read().decode()
            for p in a.getnames()
            if "codegen/host/src/" in p and p.endswith(".c")
        )


def widths(c):
    return list(map(int, re.findall(r"if \(TVMBackendParallelLaunch\([^\n]+, (\d+)\)", c)))


@pytest.mark.parametrize(
    "first,channels,method,kernel,private",
    [
        ("dense", 32, "direct", K16, 0),
        ("dense", 35, "local", K48, 63),
        ("pointwise", 35, "local", K48, 63),
        ("regular", 5, "local", K48, 63),
        ("regular", 16, "direct", K16, 0),
        ("depthwise", 7, "direct", None, 0),
        ("depthwise", 7, "local", K16, 31),
        ("regular", 5, "local", None, 63),
    ],
)
def test_candidate_width_and_scratch(tmp_path, first, channels, method, kernel, private):
    options = [variant(i, method, kernel) for i in (0, 1, 2)]
    ex = extract(tmp_path, network(first, channels=channels), {"call0": options})
    tasks = [t for t in rows(ex)["call0"] if "crt" in t.options]
    assert len({t.digest for t in tasks}) == 3
    assert len({t.tir for t in tasks}) == 1
    assert ex.config["tir.aot_preserve_parallel_for"]
    for task in tasks:
        launch = task.options["crt"]["launch"]
        assert task.execution.cpu_ids == ((0, 1) if launch == 2 else (0,))
        assert not task.scratch_bytes and task.private_bytes == private
        assert task.launch_included and task.schedule == "fixed"
        factory = fc.build_crt_candidate(ex, {"call0": task.id})
        src = code(tmp_path, factory)
        assert widths(src) == ([launch] if launch else [])
        assert ("esp.vmulas.s8.xacc" in src) == bool(kernel)
        assert "TVMBackendAllocWorkspace" not in src and "TVMBackendFreeWorkspace" not in src
        if private:
            assert f"int8_t patch[{private}]" in src
            if launch:
                assert src.index("_lambda(int task_id") < src.index(f"int8_t patch[{private}]")
                assert src.index(f"int8_t patch[{private}]") < src.index(
                    "TVMBackendParallelLaunch("
                )
            assert "flex_crt_prefix16(const int8_t*" not in src


def test_one_core(tmp_path):
    ex = extract(tmp_path, network(), {"call0": [variant(1, "local", K48)]}, workers=1)
    task = next(t for t in rows(ex)["call0"] if "crt" in t.options)
    assert widths(code(tmp_path, fc.build_crt_candidate(ex, {"call0": task.id}))) == [1]
    with pytest.raises(ValueError, match="worker|thread"):
        extract(tmp_path, network(), {"call0": [variant(2)]}, workers=1)


def test_mixed_selection_and_replay(tmp_path):
    ex = extract(
        tmp_path,
        network(second=True),
        {
            "call0": [variant(i, "local", K48) for i in (0, 1, 2)],
            "call2": [variant(i, "local", K16) for i in (0, 1, 2)],
        },
    )
    table = rows(ex)
    obs = []
    for name, tasks in table.items():
        for task in tasks:
            # Artificial costs in this unit test, never a silicon measurement.
            want = {"call0": 2, "call2": 1}.get(name)
            width = task.options.get("crt", {}).get("launch")
            us = 10 if width == want else 100
            obs.append(fc.observe(ex, task.id, correct=True, launch_ok=True, run_secs=[us * 1e-6]))
    selected = fc.select_graph(ex, obs, switch_us=3.0)
    assert selected.total_us == pytest.approx(33.0)
    assert selected.peak_bytes >= 126
    assert len(selected.charges) == 1
    assert selected.calls["call0"].crt == fc.CRTContraction("local", 2, K48)
    assert selected.calls["call0"].execution.cpu_ids == (0, 1)
    assert selected.calls["call2"].spatial.algorithm == "local"
    replay = fc.GraphSelection.from_json(selected.to_json())
    c = code(tmp_path, fc.build(ex, replay))
    assert sorted(widths(c)) == [1, 2]
    assert "esp.movx.r.xacc.l" in c and "esp.srs.s.xacc" in c
    # A missing handover price must not buy a free transition.
    one = fc.select_graph(ex, obs)
    assert one.total_us == pytest.approx(120.0)
    assert widths(code(tmp_path, fc.build(ex, one))) in ([1], [1, 1])
    with pytest.raises(ValueError):
        fc.build_crt_candidate(ex, {"call0": table["call0"][0].id})


def test_denials(tmp_path):
    for args in (("bad", 1), ("local", 3), ("direct", -1), ("direct", True)):
        with pytest.raises((TypeError, ValueError)):
            fc.CRTContraction(*args)
    with pytest.raises(ValueError):
        replace(variant(2), kernel=K16)
    for mod, option, why in (
        (network("depthwise"), variant(1, "direct", K16), "depthwise"),
        (network(), variant(2, "direct", K16), "channel"),
        (network("depthwise"), variant(1, "local", K48), "reduction"),
        (network("dense", rows=1), variant(2), "work"),
        (network(dtype="uint8"), variant(1), "int8"),
        (network(), variant(2, "local", "not_available"), "kernel"),
    ):
        with pytest.raises(ValueError, match=why):
            extract(tmp_path, mod, {"call0": [option]})
    for resource in (
        Resources("crt", 2, 128),
        Resources("crt", 2, 125, {"all": (0, 1)}, True),
        Resources("crt", 2, 128, {"all": (1, 0)}, True),
    ):
        with pytest.raises(ValueError, match="scratch|topology|pinned"):
            extract(tmp_path, network(), {"call0": [variant(2, "local", K48)]}, resources=resource)


def test_large_row_uses_private_stack(tmp_path):
    ex = extract(
        tmp_path,
        network("dense", channels=1033),
        {"call0": [variant(2, "local", K16)]},
        resources=Resources("crt", 2, 2200, {"all": (0, 1)}, True),
    )
    task = next(t for t in rows(ex)["call0"] if "crt" in t.options)
    src = code(tmp_path, fc.build_crt_candidate(ex, {"call0": task.id}))
    assert "int8_t patch[1055]" in src
    assert "TVMBackendAllocWorkspace" not in src
    for option in ("tir.aot_require_parallel_num_tasks", "tir.max_stack_alloca"):
        bad = replace(ex, config={k: v for k, v in ex.config.items() if k != option})
        with pytest.raises(ValueError, match="stale CRT"):
            fc.build_crt_candidate(bad, {"call0": task.id})


def test_compiled_mixed_aot(tmp_path):
    """Run the actual C entry and deliberately cap the adapter on a second invocation."""
    ex = extract(
        tmp_path,
        network(second=True),
        {"call0": [variant(2, "local", K48)], "call2": [variant(1, "local", K16)]},
    )
    picks = {
        name: next((t.id for t in group if "crt" in t.options), group[0].id)
        for name, group in rows(ex).items()
    }
    code(tmp_path, fc.build_crt_candidate(ex, picks))
    paths = []
    with tarfile.open(tmp_path / "model.tar") as model:
        for f in model:
            if "codegen/host/src/" in f.name and f.name.endswith(".c"):
                path = tmp_path / Path(f.name).name
                path.write_bytes(model.extractfile(f).read())
                paths.append(path)
    driver = r"""
#include <stdint.h>
#include <tvm/runtime/c_backend_api.h>
int tvmgen_default_run(TVMValue*,int*,int,TVMValue*,int*,void*);
static int launches;
static int cap;

int TVMBackendParallelLaunch(FTVMParallelLambda f,void* data,int n) {
  launches = launches*10+n;
  if (cap && n>cap) n=cap;
  TVMParallelGroupEnv env={.num_task=n};
  for (int id=n-1;id>=0;--id) if (f(id,&env,data)) return -1;
  return 0;
}

int run(int8_t* x,int32_t* y,int workers) {
  int64_t in_shape[]={1,5,7,5}, out_shape[]={1,4,4,7};
  DLTensor input={x,{kDLCPU,0},4,{kDLInt,8,1},in_shape,0,0};
  DLTensor output={y,{kDLCPU,0},4,{kDLInt,32,1},out_shape,0,0};
  TVMValue args[]={{.v_handle=&input},{.v_handle=&output}},out;
  int types[]={kTVMDLTensorHandle,kTVMDLTensorHandle},type;
  launches=0;
  cap=workers;
  if (!tvmgen_default_run(args,types,1,&out,&type,NULL) || launches) return -99;
  int rc=tvmgen_default_run(args,types,2,&out,&type,NULL);
  return rc==0?launches:-launches;
}
"""
    lib = tmp_path / "test.so"
    crt = Path(tvm.micro.get_standalone_crt_dir())
    subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-fno-strict-aliasing",
            "-Wl,-Bsymbolic",
            "-Wl,-z,defs",
            "-DTVM_FLEX_PIE_PORTABLE_TEST=1",
            "-I",
            crt / "include",
            *paths,
            "-x",
            "c",
            "-",
            "-o",
            lib,
        ],
        input=driver,
        check=True,
        text=True,
    )
    run = ctypes.CDLL(str(lib)).run
    run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    run.restype = ctypes.c_int
    rng = np.random.default_rng(42)
    w = (np.arange(315) - 42).astype("int8").reshape(3, 3, 5, 7).astype("int64")
    d = (np.arange(63) - 42).reshape(3, 3, 7)
    for offset in range(16):
        raw = rng.integers(-128, 128, size=5 * 7 * 5 + 16, dtype="int8")
        x = raw[offset : offset + 175].reshape(5, 7, 5)
        image = np.pad(x, ((1, 0), (0, 2), (0, 0)))
        y = np.stack(
            [
                image[i : i + 3, j : j + 3].reshape(-1) @ w.reshape(-1, 7)
                for i in range(4)
                for j in range(0, 8, 2)
            ]
        ).reshape(4, 4, 7)
        z = np.pad(y.astype("int8"), ((0, 2), (1, 1), (0, 0)))
        ref = np.stack(
            [(z[i : i + 3, j : j + 3] * d).sum((0, 1)) for i in range(4) for j in range(4)]
        ).ravel()
        guard = np.full(ref.size + 32, -123456789, dtype="int32")
        out = guard[16:-16]
        assert run(x.ctypes.data, out.ctypes.data, 1) == -2
        assert np.all(guard == -123456789)
        assert run(x.ctypes.data, out.ctypes.data, 2) == 21
        np.testing.assert_array_equal(out, ref)
        assert np.all(guard[:16] == -123456789) and np.all(guard[-16:] == -123456789)


def test_pie_menu(tmp_path):
    from tvm.driver import flex

    def menu(mod, **kw):
        report = flex.describe(flex.Model(mod, {}))
        return fc.pie_menu(report, workers=2, scratch_bytes=2048, **kw)

    report = menu(network(second=True))
    assert set(report.per_call) == {"call0", "call2"}
    assert len(report.per_call["call0"]) == 12  # C direct/local, tiled PIE and full-K SW32
    assert len(report.per_call["call2"]) == 9  # C direct/local and a 16-byte channel patch
    assert {v.crt.launch for v in report.per_call["call2"]} == {0, 1, 2}
    assert {e.id for e in report.profile.catalog.entries} == {K16, K48}
    assert not any(
        e.options.pie and e.options.pie.mode == "hw" for e in report.profile.catalog.entries
    )
    assert len(menu(network("dense", channels=512)).per_call["call0"]) == 42
    enabled = menu(network("dense", channels=512), hardware_limit=4095)
    assert len(enabled.per_call["call0"]) == 72
    assert len(enabled.profile.catalog.entries) == 11
    assert enabled.profile.core.cpu_ids == (0, 1)
    assert any(v.reason == "depthwise" for v in report.points)
    assert sum(v.reason is None for v in report.points) == 21
    small = menu(network("dense", channels=32, rows=1))
    assert all(v.crt.launch < 2 for v in small.per_call["call0"])
    assert any(v.reason == "work" for v in small.points)
    for option in report.per_call["call0"]:
        assert fc.CRTContraction(**option.to_dict()["crt"]) == option.crt


def test_one_launch_for_single_row(tmp_path):
    ex = extract(
        tmp_path, network("dense", rows=1, channels=32), {"call0": [variant(1, "direct", K16)]}
    )
    task = next(t for t in rows(ex)["call0"] if "crt" in t.options)
    src = code(tmp_path, fc.build_crt_candidate(ex, {"call0": task.id}))
    assert widths(src) == [1]


def test_stale_offline_weight_is_rejected(tmp_path):
    ex = extract(tmp_path, network(), {"call0": [variant(2, "local", K48)]})
    task = next(t for t in rows(ex)["call0"] if "crt" in t.options)
    key = next((link.variant, "call0") for link in ex.links if link.task == task.id)
    p = ex._primitives[key]
    values = p.arguments[1].data.numpy()
    values[0, -1] = 1
    bad = replace(
        ex, _primitives={**ex._primitives, key: replace(p, arguments=(0, relay.const(values)))}
    )
    with pytest.raises(ValueError, match="stale CRT weight"):
        fc.build_crt_candidate(bad, {"call0": task.id})


def test_packed_crt_abi_and_argument_counts(tmp_path):
    """RV32 GCC can use long for int32_t. Compare the actual CRT function types."""
    ex = extract(
        tmp_path,
        network(second=True),
        {"call0": [variant(2, "local", K48)], "call2": [variant(1, "local", K16)]},
    )
    picks = {
        name: next((t.id for t in group if "crt" in t.options), group[0].id)
        for name, group in rows(ex).items()
    }
    app = fc.build_crt_candidate(ex, picks)
    src = code(tmp_path, app)
    assert "_lambda(int task_id" in src
    pattern = r"\(int\*\) stack_tcode, (\d+), &ret_val"
    # Two operator operands plus output and two pools. A cast has only one input.
    assert re.findall(pattern, src) == ["5", "4", "5"]
    assert re.search(r"return tvmgen_default___tvm_main__\(tensors, tensor_types, 4,", src)
    assert src.count("] = kTVMDLTensorHandle;") == 2
    assert "type_code[1] : kTVMDLTensorHandle" in src
    assert "type_code[2]" not in src
    cc = shutil.which("riscv32-esp-elf-gcc")
    if not cc:
        return
    crt = Path(tvm.micro.get_standalone_crt_dir())
    with tarfile.open(tmp_path / "model.tar") as model:
        for path in model.getnames():
            if "codegen/host/src/" not in path or not path.endswith(".c"):
                continue
            data = model.extractfile(path).read().decode()
            if "TVMBackendParallelLaunch(" in data:
                for inv in app.flex_manifest.invocations:
                    data += f'\n_Static_assert(__builtin_types_compatible_p(__typeof__(&{inv.symbol}),TVMBackendPackedCFunc),"packed ABI");\n'
            subprocess.run(
                [
                    cc,
                    "-std=gnu11",
                    "-march=rv32imafc_zicsr_zifencei_zaamo_zalrsc_xespv2p1",
                    "-mabi=ilp32f",
                    "-Werror=incompatible-pointer-types",
                    "-fsyntax-only",
                    "-I",
                    crt / "include",
                    "-x",
                    "c",
                    "-",
                ],
                input=data,
                text=True,
                check=True,
            )
