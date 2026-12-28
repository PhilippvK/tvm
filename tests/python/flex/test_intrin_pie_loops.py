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

"""PIE loop catalogs, exact tails, XACC bounds and the offline P4 ISA contract."""
import ctypes
from dataclasses import replace
import re
import shutil
import subprocess
import tarfile

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.driver import flex
from leaf_fixtures import pie
from tvm.flex.intrin.artifact import artifact
from tvm.flex.intrin.catalog import builtin_catalog
from tvm.flex.intrin.match import implementation_checks, target_checks
from tvm.flex.intrin.schema import Kernel
from tvm.flex.target import resolve

BODIES = (32, 64, 128, 256, 512)
ARCH = "rv32imafc_zicsr_zifencei_zaamo_zalrsc"
GCC = "riscv32-esp-elf-gcc"
DUMP = "riscv32-esp-elf-objdump"
cross = pytest.mark.skipif(
    not shutil.which(GCC) or not shutil.which(DUMP), reason="ESP-IDF P4 cross tools absent"
)


def entries(k, **options):
    return [v.entry for v in pie.choices(k, **options) if v.entry is not None]


def target(tmp_path, kernels, workers=1):
    path = tmp_path / "p4.json"
    path.write_text(pie.profile(kernels, workers=workers).to_json())
    return f"c -device=flex_cpu -profile={path} -intrinsics=pie -num-cores={workers}"


def test_catalog_is_finite_and_hw_opt_in():
    assert len(pie.choices(512)) == 11
    assert len(entries(512)) == 6
    assert len(entries(512, hardware_limit=4095)) == 11
    assert len(entries(15)) == 0
    assert len(entries(16)) == 1
    assert len(entries(63)) == 1
    assert len(entries(65)) == 2
    for v in pie.choices(512):
        assert (v.entry is None) == (v.mode == "hw")
        assert (v.reason is None) == (v.entry is not None)
    for k in (-1, 0, False, 8.5):
        with pytest.raises(ValueError):
            pie.choices(k)
    for limit in (False, 0, 4096, 1.0):
        with pytest.raises(ValueError):
            pie.choices(512, hardware_limit=limit)
    for args in (("bad", 32), ("sw", 16), ("sw", 64, 1), ("hw", 64), ("hw", 512, 4096)):
        with pytest.raises(ValueError):
            pie.loop_parameters(*args)
    assert '"pie"' not in builtin_catalog().get("i8_dot4").to_json()


@pytest.mark.parametrize("body", BODIES)
def test_loop_bounds_and_recovery(body):
    def choice(mode, k, limit=4095):
        return next(
            v for v in pie.choices(k, hardware_limit=limit) if (v.mode, v.body) == (mode, body)
        )

    assert choice("hw", body - 1).reason == "short"
    assert choice("hw", body).entry
    assert choice("hw", 2 * body, 1).reason == "limit"
    assert choice("hw", 4096 * body - 1).entry
    assert choice("hw", 4096 * body).reason == "limit"
    assert choice("sw", 4096 * body).entry
    assert choice("sw", (1 << 25) - 1).entry
    assert choice("sw", 1 << 25).reason == "saturation"


def test_full_contract(tmp_path):
    kernels = entries(513, hardware_limit=2)
    for entry in kernels:
        assert Kernel.from_json(entry.to_json()) == entry
        assert not list(implementation_checks(entry))
        assert list(
            implementation_checks(replace(entry, options=replace(entry.options, loop=None)))
        )
        assert list(implementation_checks(replace(entry, options=replace(entry.options, unroll=1))))
        assert list(
            implementation_checks(
                replace(entry, requirements=replace(entry.requirements, extensions=()))
            )
        )
        assert list(
            implementation_checks(
                replace(
                    entry,
                    instruction=replace(entry.instruction, op=replace(entry.instruction.op, k=16)),
                )
            )
        )
    entry = kernels[0]
    bad = replace(builtin_catalog().get("i8_dot4"), options=entry.options)
    assert list(implementation_checks(bad))
    for workers in (1, 2):
        state = resolve(target(tmp_path, kernels, workers))
        assert state.threads == workers
        assert not list(target_checks(entry, state))
        if workers == 2:
            assert list(
                target_checks(entry, replace(state, runtime=replace(state.runtime, affinity=False)))
            )
        assert len({artifact(state, e.id).symbol for e in kernels}) == len(kernels)
    for count in (True, 0, 3):
        with pytest.raises(ValueError):
            pie.profile(kernels, workers=count)


@pytest.mark.parametrize("op", ["dense", "pointwise"])
def test_dispatch_with_tail(tmp_path, op):
    k = 83
    w = np.arange(k * 5, dtype="int8").reshape(5, k)
    if op == "dense":
        x = relay.var("x", shape=(3, k), dtype="int8")
        y = relay.nn.dense(x, relay.const(w), out_dtype="int32")
    else:
        x = relay.var("x", shape=(1, 3, 1, k), dtype="int8")
        y = relay.nn.conv2d(
            x,
            relay.const(w.T.reshape(1, 1, k, 5)),
            data_layout="NHWC",
            kernel_layout="HWIO",
            out_dtype="int32",
        )

    mod = tvm.IRModule.from_expr(relay.Function([x], y))
    model = flex.Model(mod, {})
    for kernel in entries(k):
        spec = target(tmp_path, [kernel])
        assert flex.assess(model, target=spec).layers[0].selected == kernel.id
        imp = artifact(resolve(spec), kernel.id)
        path = tmp_path / (kernel.id + ".tar")
        flex.compile(
            model,
            target=spec,
            output_format="mlf",
            package_path=str(path),
            runtime=relay.backend.Runtime("crt", {"system-lib": True}),
            executor=relay.backend.Executor("aot"),
        )
        with tarfile.open(path) as archive:
            code = "\n".join(
                archive.extractfile(f).read().decode()
                for f in archive.getnames()
                if "codegen/host/src/" in f and f.endswith(".c")
            )
        assert imp.source.strip() in code
        assert code.count(imp.symbol + "(") >= 2


def source(tmp_path, kernels):
    state = resolve(target(tmp_path, kernels))
    for index, kernel in enumerate(kernels):
        imp = artifact(state, kernel.id)
        yield imp.source
        yield f"int32_t run{index}(int8_t* a,int8_t* b,int32_t acc) {{return {imp.symbol}(a,b,acc);}}\n"


def test_bytewise_path(tmp_path):
    kernel_list = [
        entry
        for k in (32, 65, 131073, 547)
        for entry in entries(k, hardware_limit=4095)
        if entry.options.loop and (k != 131073 or entry.options.loop.body == 32)
    ]
    so = tmp_path / "portable.so"
    subprocess.run(
        [
            "cc",
            "-Wall",
            "-Werror",
            "-O2",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-shared",
            "-fPIC",
            "-DTVM_FLEX_REFERENCE_IMPL=1",
            "-x",
            "c",
            "-",
            "-o",
            str(so),
        ],
        input="".join(source(tmp_path, kernel_list)),
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    rng = np.random.default_rng(42)
    for index, entry in enumerate(kernel_list):
        run = getattr(lib, "run" + str(index))
        run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        run.restype = ctypes.c_int32
        k = entry.instruction.op.k
        for offset in range(16):
            a, b = rng.integers(-128, 128, size=(2, k + 16), dtype="int8")
            a, b = a[offset : offset + k], b[(offset * 3) % 16 : (offset * 3) % 16 + k]
            if offset <= 1:
                a[:], b[:] = -128, -128 if offset == 0 else 127
            acc = -(1 << 31) if offset % 2 else (1 << 31) - 1
            ref = int(a.astype("int64") @ b.astype("int64")) + acc
            assert run(a.ctypes.data, b.ctypes.data, acc) == ctypes.c_int32(ref).value


def compile_dot(tmp_path, entry, policy=True, isa=True):
    path = tmp_path / "run.elf"
    hw = entry.options.loop.mode == "hw"
    flags = (
        ["-DTVM_FLEX_PIE_HWLOOP_ENTER()=((void)0)", "-DTVM_FLEX_PIE_HWLOOP_LEAVE()=((void)0)"]
        if policy
        else []
    )
    arch = ARCH + ("_xesploop" if hw and isa else "") + "_xespv2p1"
    result = subprocess.run(
        [
            GCC,
            "-march=" + arch,
            "-O2",
            "-mabi=ilp32f",
            "-Werror",
            "-ffreestanding",
            "-Wl,-e,run0",
            "-nostdlib",
            *flags,
            "-x",
            "c",
            "-",
            "-o",
            str(path),
        ],
        input="".join(source(tmp_path, [entry])),
        capture_output=True,
        text=True,
        check=False,
    )
    if not policy or not isa:
        assert result.returncode
        return result.stderr
    assert result.returncode == 0, result.stderr
    return subprocess.check_output([DUMP, "-d", str(path)], text=True)


@cross
def test_no_implicit_hwloop_state(tmp_path):
    hw = entries(79, hardware_limit=4095)[-1]
    assert hw.options.loop.mode == "hw"
    assert "HWLOOP" in compile_dot(tmp_path, hw, policy=False)
    assert "xesploop" in compile_dot(tmp_path, hw, isa=False)


@cross
@pytest.mark.parametrize("mode", ["sw", "hw"])
@pytest.mark.parametrize("body", BODIES)
def test_linked_instruction_order(tmp_path, mode, body):
    # Three complete bodies, one vector epilogue and seven exact scalar products.
    k = body * 3 + 23
    entry = next(
        v.entry for v in pie.choices(k, hardware_limit=4095) if (v.mode, v.body) == (mode, body)
    )
    asm = compile_dot(tmp_path, entry)
    part = asm[asm.index("esp.zero.xacc") : asm.index("esp.movx.r.xacc.l")]
    assert part.count("esp.lp.setup") == (mode == "hw")
    assert part.count("esp.vld.128.ip") == 2 * (body // 16 + 1)
    assert part.count("esp.vmulas.s8.xacc") == body // 16 + 1
    # In the linked image the entire HW loop (including both end NOPs) is
    # word aligned. Linking can relax an unprotected setup even with an aligned .o.
    words = re.findall(r"^\s*([0-9a-f]+):\s+([0-9a-f]+)[ \t]+(\S.*)$", part, re.M)
    assert all(int(pc, 16) % 4 == 0 and len(code) == 8 for pc, code, _ in words)
    if mode == "hw":
        assert words[0][2].startswith("esp.lp.setup")
        assert words[1][2].startswith("esp.vld")
        assert words[-4][2].strip() == "nop" and words[-5][2].strip() == "nop"
        count_reg, end = re.search(r"0,(\w+),\d+\s+# ([a-f0-9]+)", words[0][2]).groups()
        assert end == words[-4][0]
        body_ops = words[1:-5]
    else:
        count_reg, start = re.search(r"bnez\s+(\w+),([a-f0-9]+)", words[-4][2]).groups()
        assert start == words[0][0]
        assert words[-5][2].split() == ["addi", f"{count_reg},{count_reg},-1"]
        body_ops = words[:-5]
    assert re.search(rf"\bli\s+{count_reg},3\b", asm)
    # Execute the linked load/update stream symbolically. Verify both streams
    # consume each input block once, in order, even after post-increment.
    cursor = {}
    qregs = {}
    products = []
    for _, _, text in body_ops * 3 + words[-3:]:
        opcode, operands = text.split()
        if opcode == "esp.vld.128.ip":
            q, ptr, step = operands.split(",")
            assert ptr != count_reg and step == "16" and q not in qregs
            qregs[q] = (ptr, cursor.get(ptr, 0))
            cursor[ptr] = qregs[q][1] + 16
        else:
            assert opcode == "esp.vmulas.s8.xacc"
            left, right = [qregs.pop(q) for q in operands.split(",")]
            assert left[0] != right[0] and left[1] == right[1]
            products.append(left[1])
    assert not qregs and len(cursor) == 2
    assert products == list(range(0, k - k % 16, 16))
    assert set(cursor.values()) == {k - k % 16}


@cross
@pytest.mark.parametrize("body", BODIES)
def test_linked_loop_count_boundary(tmp_path, body):
    """Check the register loaded into the actual loop on both sides of the limit."""
    for count in (4095, 4096):
        choices = [p for p in pie.choices(body * count, hardware_limit=4095) if p.body == body]
        hw = next(p for p in choices if p.mode == "hw")
        if count == 4095:
            entry = hw.entry
        else:
            assert hw.reason == "limit" and hw.entry is None
            entry = next(p.entry for p in choices if p.mode == "sw")
        asm = compile_dot(tmp_path, entry)
        prefix, loop = asm.split("esp.zero.xacc")
        loop = loop.split("esp.movx.r.xacc.l")[0]
        assert loop.count("esp.vmulas.s8.xacc") == body // 16
        if count == 4095:
            reg = re.search(r"esp\.lp\.setup\s+0,(\w+),", loop).group(1)
            load = re.search(rf"\baddi\s+{reg},(\w+),-1\b", prefix)
            assert load and re.search(rf"\blui\s+{load.group(1)},0x1\b", prefix[: load.start()])
            assert "bnez" not in loop
        else:
            assert "esp.lp." not in asm
            reg = re.search(r"\bbnez\s+(\w+),", loop).group(1)
            assert re.search(rf"\blui\s+{reg},0x1\b", prefix)
            assert re.search(rf"\baddi\s+{reg},{reg},-1\b", loop)
