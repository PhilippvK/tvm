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

"""ESP32-P4 signed PIE dots. Host tests and offline cross-codegen only."""

import ctypes
from dataclasses import replace
import shutil
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.driver import flex
from tvm.flex.intrin.artifact import artifact
from leaf_fixtures import APPS, pie as asset
from tvm.flex.intrin.match import implementation_checks, target_checks
from tvm.flex.target import resolve
from tvm.relay.backend import Executor, Runtime


@pytest.fixture(scope="module", autouse=True)
def targets(tmp_path_factory):
    global BASE, PIE
    profile = tmp_path_factory.mktemp("target") / "input.json"
    profile.write_text(asset.profile([asset.dot16()]).to_json())
    BASE = f"c -device=flex_cpu -profile={profile}"
    PIE = BASE + " -intrinsics=pie"


NAME = "pie_i8_dot16"


def model(op, k, dtype="int8"):
    w = np.arange(7 * k, dtype=dtype).reshape(7, k)
    if op == "dense":
        x = relay.var("x", shape=(3, k), dtype=dtype)
        y = relay.nn.dense(x, relay.const(w), out_dtype="int32")
    elif op == "pointwise":
        x = relay.var("x", shape=(1, 1, 3, k), dtype=dtype)
        y = relay.nn.conv2d(
            x,
            relay.const(w.T.reshape(1, 1, k, 7)),
            data_layout="NHWC",
            kernel_layout="HWIO",
            out_dtype="int32",
        )
    else:
        x = relay.var("x", shape=(1, k, 1, 3), dtype=dtype)
        y = relay.nn.conv2d(x, relay.const(w.reshape(7, k, 1, 1)), out_dtype="int32")
    return flex.Model(tvm.IRModule.from_expr(y), {})


def test_pie_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import sys
sys.path.insert(0,{str(APPS)!r})
from tvm.flex.target import resolve
from tvm.flex.intrin.artifact import artifact
from flex_models import pie
entry = pie.dot16()
state = resolve({PIE!r})
assert state.enabled == ('pie',)
assert "tvm.flex.intrin.pie" not in sys.modules
assert "flex_models.qacc" not in sys.modules
artifact(state, {NAME!r})
assert "tvm.flex.intrin.pie" not in sys.modules
assert "flex_models.qacc" not in sys.modules
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("op", ["dense", "pointwise"])
def test_pie_selection(op):
    assert not resolve(BASE).enabled
    assert not resolve("llvm" + PIE[1:]).enabled
    for target in (BASE, "llvm" + PIE[1:]):
        assert flex.assess(model(op, 32), target=target).layers[0].selected is None
    for k in (16, 32, 48):
        assert flex.assess(model(op, k), target=PIE).layers[0].selected == NAME
    assert flex.assess(model(op, 32, "uint8"), target=PIE).layers[0].selected is None
    for k in (1, 15, 17, 31, 33):
        assert flex.assess(model(op, k), target=PIE).layers[0].selected is None
    assert flex.assess(model("nchw", 32), target=PIE).layers[0].selected is None


def test_pie_requires_exact_target_and_abi():
    spec = asset.dot16()
    target = resolve(PIE)
    assert not list(target_checks(spec, target))
    for other in ("llvm" + PIE[1:], "c -device=flex_cpu -profile=cv32e40p_verilator"):
        assert list(target_checks(spec, resolve(other)))
    altered = replace(spec, requirements=replace(spec.requirements, extensions=()))
    assert list(implementation_checks(altered))
    for altered_target in (
        replace(target, threads=2),
        replace(
            target,
            profile=replace(
                target.profile, core=replace(target.profile.core, name="other_pie_device")
            ),
        ),
        replace(target, options=dict(target.options, mtriple="riscv32-linux-gnu")),
    ):
        assert "target" in [reason.code for reason in target_checks(spec, altered_target)]
    with pytest.raises(ValueError, match="one output"):
        replace(spec.instruction.op, n=2)
    for attr in ({"k": 8}, {"k": 32}):
        inst = replace(spec.instruction, op=replace(spec.instruction.op, **attr))
        assert list(implementation_checks(replace(spec, instruction=inst)))
    assert list(implementation_checks(replace(spec, options=replace(spec.options, unroll=2))))


@pytest.mark.parametrize("op", ["dense", "pointwise"])
@pytest.mark.parametrize("k", [31, 32])
def test_pie_aot(tmp_path, op, k):
    data = model(op, k)
    path = tmp_path / "p4.tar"
    flex.compile(
        data,
        target=PIE,
        output_format="mlf",
        package_path=str(path),
        runtime=Runtime("crt", {"system-lib": True}),
        executor=Executor("aot"),
    )
    with tarfile.open(path) as archive:
        code = "\n".join(
            archive.extractfile(f).read().decode()
            for f in archive.getnames()
            if "codegen/host/src/" in f and f.endswith(".c")
        )
    imported = artifact(resolve(PIE), NAME)
    assert (imported.source.strip() in code) == (k == 32)
    assert (code.count(imported.symbol + "(") >= 2) == (k == 32)
    assert ("esp.vmulas.s8.xacc" in code) == (k == 32)


def dot_source():
    imp = artifact(resolve(PIE), NAME)
    return (
        imp.source
        + f"""
int32_t run(int8_t *a,int8_t *b,int32_t acc) {{
    return {imp.symbol}(a,b,acc);
}}
"""
    )


@pytest.mark.parametrize("unroll", [None, False, True])
def test_pie_portable_contract(tmp_path, unroll):
    """Test the explicit portable path only. No emulation of PIE execution."""
    from tvm.flex.intrin.schema import Implementation, Requirements
    from tvm.flex.intrin.source import source_code

    if unroll is None:
        source = dot_source()
    else:
        pie = asset.dot16()
        control = replace(
            pie,
            id="portable_dot",
            leaf=None,
            family="portable_dotp",
            requirements=Requirements(),
            implementation=Implementation("kernel", "dot_i8_loop_v1"),
            options=replace(pie.options, explicit_unroll=unroll),
        )
        source = source_code(control, "run", external=True)
        assert "esp." not in source
        assert ("for (" in source) != unroll
    path = tmp_path / "dot.so"
    subprocess.run(
        [
            "cc",
            "-DTVM_FLEX_REFERENCE_IMPL=1",
            "-std=c11",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-x",
            "c",
            "-",
            "-o",
            str(path),
        ],
        input=source,
        check=True,
        text=True,
    )
    lib = ctypes.CDLL(str(path))
    dot = lib.run
    dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    dot.restype = ctypes.c_int32
    rng = np.random.default_rng(42)
    a, b = rng.integers(-128, 128, (2, 64), dtype=np.int8)
    for offset_a in range(16):
        for offset_b in range(16):
            p, q = 16 + offset_a, 16 + offset_b
            for va, vb in ((None, None), (-128, -128), (-128, 127), (127, 127), (0, -128)):
                x, y = a.copy(), b.copy()
                if va is not None:
                    x[p : p + 16], y[q : q + 16] = va, vb
                before = (x.copy(), y.copy())
                ref = sum(int(x[p + i]) * int(y[q + i]) for i in range(16))
                for start in (0, -3, 17, -(2 ** 31), 2 ** 31 - 1):
                    assert (
                        dot(x.ctypes.data + p, y.ctypes.data + q, start)
                        == ctypes.c_int32(start + ref).value
                    )
                np.testing.assert_array_equal(before, (x, y))


@pytest.mark.skipif(
    not all(shutil.which("riscv32-esp-elf-" + name) for name in ("gcc", "objdump")),
    reason="missing ESP32-P4 cross tools",
)
def test_pie_instructions(tmp_path):
    path = tmp_path / "dot.o"
    arch = "rv32imafc_zicsr_zifencei_zaamo_zalrsc"
    cmd = [
        "riscv32-esp-elf-gcc",
        "-O2",
        "-mabi=ilp32f",
        "-Werror",
        "-c",
        "-x",
        "c",
        "-",
        "-o",
        str(path),
    ]
    source = dot_source()
    bad = subprocess.run(
        cmd + ["-march=" + arch], input=source, text=True, capture_output=True, check=False
    )
    assert bad.returncode and "xespv" in bad.stderr
    subprocess.run(cmd + ["-march=" + arch + "_xespv2p1"], input=source, check=True, text=True)
    asm = subprocess.check_output(["riscv32-esp-elf-objdump", "-d", str(path)], text=True)
    for op, n in (
        ("esp.zero.xacc", 1),
        ("esp.vld.128.ip", 2),
        ("esp.vmulas.s8.xacc", 1),
        ("esp.srs.s.xacc", 1),
    ):
        assert asm.count(op) == n
    assert "esp.lp." not in asm
