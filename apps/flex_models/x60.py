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

"""On-demand full-reduction microkernels for signed INT8 GEMM on X60.

All functions follow the ordinary RV64 LP64D calling convention. The caller
must verify VLEN=256 and the per-core extensions before scheduling a panel.
B is packed offline in [N/n, K/step, n, step] order. The result is a
row-major M x N matrix and each tile is written exactly once.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import subprocess


@dataclass(frozen=True)
class Panel:
    """One register block. Unroll counts native reduction steps, not bytes."""

    family: str
    m: int
    n: int
    unroll: int

    def __post_init__(self):
        if not all(type(v) is int for v in (self.m, self.n, self.unroll)):
            raise ValueError("integer panel dimensions required")
        if self.family == "ime1":
            valid = self.m in (4, 8) and self.n in (4, 8, 16) and self.unroll in (1, 2, 4)
        elif self.family == "rvv":
            valid = (
                self.m in (1, 2, 4, 8)
                and self.n in (8, 16, 32, 64)
                and self.m * self.n <= 128
                and self.unroll in (1, 2, 4, 8)
            )
        else:
            valid = False
        if not valid:
            raise ValueError(f"unsupported X60 register block {self}")

    @property
    def step(self):
        return 8 if self.family == "ime1" else 1

    def fits(self, m, n, k):
        return _fits(self, m, n, k)

    @property
    def symbol(self):
        return f"flex_x60_{self.family}_m{self.m}n{self.n}u{self.unroll}"

    @property
    def pack_symbol(self):
        return f"flex_x60_interleave_{self.m}" if self.family == "ime1" else None


@dataclass(frozen=True)
class ImportedPanel:
    """A trusted caller's precompiled panel and its required input granularity.

    The payload is supplied separately to CPUDeployment. RVV reads A directly.
    IME1 calls <symbol>_pack to interleave one row panel into private scratch.
    The weight layout is [N/n, K/step, n, step] and K is a multiple of
    step * unroll. The caller must establish numerical and ABI correctness.
    """

    family: str
    m: int
    n: int
    step: int
    unroll: int
    symbol: str
    object_sha256: str

    def __post_init__(self):
        if self.family not in ("rvv", "ime1"):
            raise ValueError("expected an X60 family")
        if not all(type(v) is int and v > 0 for v in (self.m, self.n, self.step, self.unroll)):
            raise ValueError("positive integer panel dimensions required")
        if self.family == "ime1" and (self.step != 8 or self.m % 4 or self.n % 4):
            raise ValueError("IME1 requires whole 4x4x8 tiles")
        if not isinstance(self.symbol, str) or not re.fullmatch(
            r"flex_x60_ext_[a-z0-9_]+", self.symbol
        ):
            raise ValueError("invalid imported X60 panel symbol")
        if not isinstance(self.object_sha256, str) or not re.fullmatch(
            r"[a-f0-9]{64}", self.object_sha256
        ):
            raise ValueError("invalid X60 object digest")

    def fits(self, m, n, k):
        return _fits(self, m, n, k)

    @property
    def pack_symbol(self):
        return self.symbol + "_pack" if self.family == "ime1" else None


def _fits(panel, m, n, k):
    return all(
        type(dim) is int and dim > 0 and dim % tile == 0
        for dim, tile in ((m, panel.m), (n, panel.n), (k, panel.step * panel.unroll))
    )


def _llvm_tool(name):
    """Use sibling tools from the LLVM configured for this TVM build."""
    from tvm.support import libinfo

    config = Path(libinfo()["USE_LLVM"])
    if config.name.startswith("llvm-config"):
        candidate = config.with_name(name + config.name[len("llvm-config") :])
        if candidate.is_file():
            return str(candidate)
    return name


def verify_object(entries, data):
    """Check a trusted ELF payload against every selected ABI before linking."""
    if not isinstance(data, bytes):
        raise ValueError("missing X60 import object")
    digest = hashlib.sha256(data).hexdigest()
    names = set()
    for entry in entries:
        spec = panel_for(entry)
        if isinstance(spec, ImportedPanel) and spec.object_sha256 != digest:
            raise ValueError("X60 import object digest mismatch")
        names.add(spec.symbol)
        if spec.pack_symbol:
            names.add(spec.pack_symbol)
    if (
        len(data) < 64
        or data[:7] != b"\x7fELF\x02\x01\x01"
        or data[16:20] != b"\x01\x00\xf3\x00"
        or data[48] & 6 != 4
    ):
        raise ValueError("expected an RV64 little-endian LP64D relocatable object")
    proc = subprocess.run(
        [_llvm_tool("llvm-nm"), "--defined-only", "--extern-only", "-"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    definitions = {
        fields[2]
        for line in proc.stdout.decode(errors="replace").splitlines()
        if len(fields := line.split()) == 3 and fields[1] == "T"
    }
    if proc.returncode or not names or not names.issubset(definitions):
        raise ValueError("X60 import object is missing required text symbols")
    return digest


def vmadot(dest, left, right):
    """Signed IME1 encoding. The accumulator occupies one even register pair."""
    if (
        any(type(i) is not int or i < 0 or i >= 32 for i in (dest, left, right))
        or dest % 2
        or dest in (left & ~1, right & ~1)
    ):
        raise ValueError("invalid IME1 register allocation")
    return 0xE200302B | dest << 7 | left << 15 | right << 20


def _function(name, body):
    lines = [".p2align 4", f".globl {name}", f".type {name}, @function", name + ":"]
    lines.extend(line if line.endswith(":") else "    " + line for line in body)
    lines.extend(["    ret", f".size {name}, .-{name}"])
    return "\n".join(lines)


def _zero(first):
    yield "vsetvli t0, zero, e32, m8, ta, ma"
    for r in range(first, 32, 8):
        yield f"vmv.v.i v{r}, 0"


def _pack(p):
    # (row-major A, packed A, K). The source row stride is K bytes.
    # Preserve the order of eight consecutive int8 elements as a single unit.
    regs = ["a0", "a3", "a4", "a5", "a6", "a7", "t1", "t2"][: p.m]
    for i in range(1, p.m):
        yield f"add {regs[i]}, {regs[i-1]}, a2"
    yield f".L{p.pack_symbol}:"
    for i, reg in enumerate(regs):
        yield f"ld t0, 0({reg})"
        yield f"sd t0, {8*i}(a1)"
        yield f"addi {reg}, {reg}, 8"
    yield f"addi a1, a1, {8*p.m}"
    yield "addi a2, a2, -8"
    yield f"bnez a2, .L{p.pack_symbol}"


def _ime(p):
    # (interleaved A, packed B, row-major C, K, ldc). Registers v0..v15
    # hold two operand banks. v16..v31 hold up to eight 4x4 accumulator pairs.
    rows, cols = p.m // 4, p.n // 4
    yield from _zero(16)
    yield "vsetvli t0, zero, e8, m1, ta, ma"

    def load(step):
        bank = 8 * (step % 2)
        yield f"vl{rows}re8.v v{bank}, (a0)"
        yield f"vl{cols}re8.v v{bank+4}, (a1)"
        yield f"addi a0, a0, {32*rows}"
        yield f"addi a1, a1, {32*cols}"

    def acc(i, j):
        return 16 + 2 * (i * cols + j)

    yield f".L{p.symbol}:"
    yield from load(0)
    for step in range(p.unroll):
        if step + 1 < p.unroll:
            yield from load(step + 1)
        bank = 8 * (step % 2)
        for i in range(rows):
            for j in range(cols):
                word = vmadot(acc(i, j), bank + i, bank + 4 + j)
                # LLVM 18 supports R-format .insn but not GNU's raw .insn 4.
                yield (
                    f".insn r 0x2b, 3, 0x71, x{(word>>7)&31}, "
                    f"x{(word>>15)&31}, x{(word>>20)&31}"
                )
    yield f"addi a3, a3, -{p.unroll*8}"
    yield f"bnez a3, .L{p.symbol}"

    # Each vector contains two contiguous rows of four int32 values.
    yield "vsetivli zero, 4, e32, m1, ta, ma"
    yield "slli a4, a4, 2"
    for i in range(rows):
        for j in range(cols):
            yield f"addi t1, a2, {16*j}"
            for half in range(2):
                v = acc(i, j) + half
                yield f"vslidedown.vi v0, v{v}, 4"
                yield f"vse32.v v{v}, (t1)"
                yield "add t1, t1, a4"
                yield "vse32.v v0, (t1)"
                if not half:
                    yield "add t1, t1, a4"
        if i + 1 < rows:
            yield "slli t1, a4, 2"
            yield "add a2, a2, t1"


def _rvv(p):
    # (row-major A, packed B, row-major C, K, ldc). Reuse each weight
    # vector for all M rows. Extend operands before MAC to keep all sums i32.
    width = p.n // 8
    lmul = {8: "mf2", 16: "m1", 32: "m2", 64: "m4"}[p.n]
    rows = ["a0", "a5", "a6", "a7", "t0", "t1", "t2", "t3"][: p.m]
    yield from _zero(16)
    yield f"vsetvli t0, zero, e16, {lmul}, ta, ma"
    for i in range(1, p.m):
        yield f"add {rows[i]}, {rows[i-1]}, a3"
    yield f".L{p.symbol}:"
    for step in range(p.unroll):
        bank = (step % 2) * 8
        yield f"vle8.v v{bank}, (a1)"
        yield f"addi a1, a1, {p.n}"
        yield f"lb t4, {step}({rows[0]})"
        yield f"vsext.vf2 v{bank+4}, v{bank}"
        for i in range(p.m):
            if i + 1 < p.m:
                yield f"lb t{5-i%2}, {step}({rows[i+1]})"
            yield f"vwmacc.vx v{16+i*width}, t{4+i%2}, v{bank+4}"
    for reg in rows:
        yield f"addi {reg}, {reg}, {p.unroll}"
    yield f"addi a3, a3, -{p.unroll}"
    yield f"bnez a3, .L{p.symbol}"
    yield "slli a4, a4, 2"
    yield f"vsetvli t0, zero, e32, m{width}, ta, ma"
    for i in range(p.m):
        yield f"vse32.v v{16+i*width}, (a2)"
        if i + 1 < p.m:
            yield "add a2, a2, a4"


def assembly(panels):
    """Generate a deterministic set of position-independent functions."""
    functions = {}
    for p in panels:
        if not isinstance(p, Panel):
            raise ValueError("cannot generate an imported panel")
        functions[p.symbol] = _function(p.symbol, _ime(p) if p.family == "ime1" else _rvv(p))
        if p.pack_symbol:
            functions[p.pack_symbol] = _function(p.pack_symbol, _pack(p))
    if not functions:
        raise ValueError("empty X60 library")
    return "\n".join(
        [
            ".text",
            ".option push",
            ".option norelax",
            *(functions[name] for name in sorted(functions)),
            ".option pop",
            '.section .note.GNU-stack,"",@progbits',
            "",
        ]
    )


def assemble(panels):
    """Cross-assemble locally. No native object is loaded into the host Python process."""
    source = assembly(panels)
    cmd = [
        _llvm_tool("clang"),
        "--target=riscv64-linux-gnu",
        "-march=rv64gcv",
        "-mabi=lp64d",
        "-mno-relax",
        "-fPIC",
        "-c",
        "-x",
        "assembler",
        "-",
        "-o",
        "-",
    ]
    proc = subprocess.run(
        cmd, input=source.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
    )
    if proc.returncode:
        raise ValueError("X60 assembly failed: " + proc.stderr.decode(errors="replace")[:500])
    return proc.stdout


@lru_cache(maxsize=1)
def _source():
    return Path(__file__).read_bytes()


def kernel(panel, row_group=1, *, priority=0):
    """Describe the register tile and its K step for a version-two profile.

    The native function initializes a complete result over K, supplied as
    an ABI argument. The packed weight layout uses one reduction step.
    """
    from tvm.flex.intrin import (
        ABI,
        Codegen,
        Implementation,
        Instruction,
        Leaf,
        Machine,
        Native,
        Kernel,
        Layout,
        Operation,
        Requirements,
    )

    if type(row_group) is not int or row_group not in (1, 2, 4, 8):
        raise ValueError("invalid X60 row group")
    from tvm.flex.intrin.library import bind
    from tvm.flex.intrin.native import NativeCode

    matrix = panel.family == "ime1"
    imported = isinstance(panel, ImportedPanel)
    native = Native(
        # Imported RVV code can declare a nonstandard output extent. In
        # that case expose only the unit granularity guaranteed by its ABI.
        tile=(4, 4, 8) if matrix else (1, 8 if panel.n % 8 == 0 else 1, 1),
        library="x60_import" if imported else "x60",
        symbol=panel.symbol,
        pack_symbol=panel.pack_symbol or "",
        vector_bytes=32,
        pool_extensions=("rvv",),
        mabi="lp64d",
        mattr=("+v", "+f", "+d"),
    )
    machine = Machine(arch="riscv", xlen=64, endian="little", triple="riscv64-unknown-linux-gnu")
    entry = Kernel(
        f"{panel.symbol}_g{row_group}",
        panel.family,
        Instruction(
            Operation("gemm", panel.m, panel.n, panel.step, "int8", "int8", "int32", "initialize"),
            Layout(strides="strided"),
            None if matrix else "int16",
        ),
        ABI("int8", "int8", "int32", "pointer", "void", ("a", "b", "acc", "k", "ldc")),
        Implementation(
            "kernel", "x60_import_v1" if isinstance(panel, ImportedPanel) else "x60_panel_v1"
        ),
        Requirements(
            kinds=("llvm",), runtimes=("cpp",), extensions=("rvv", "ime1") if matrix else ("rvv",)
        ),
        options=Codegen(inline="never", unroll=panel.unroll, row_group=row_group),
        priority=priority,
        object_sha256=panel.object_sha256 if imported else None,
        leaf=Leaf(native=native, machine=machine),
    )
    code = NativeCode(assemble=None if imported else library, verify=verify_object)
    return bind(entry, code, source=_source())


def panel_for(entry):
    """Reject inconsistent or unsupported variants before selecting a generator."""
    from tvm.flex.intrin.native import panel_for as checked

    panel = checked(entry)
    if entry.object_sha256:
        p = ImportedPanel(
            entry.family,
            panel.m,
            panel.n,
            panel.step,
            panel.unroll,
            panel.symbol,
            entry.object_sha256,
        )
    else:
        p = Panel(entry.family, panel.m, panel.n, panel.unroll)
    if p.symbol != panel.symbol or (p.pack_symbol or "") != panel.pack_symbol:
        raise ValueError("unexpected X60 panel ABI")
    return p


def profile(base, entries):
    """Create an explicit opt-in X60 catalog, leaving the built-in profile intact."""
    from tvm.flex.intrin import Catalog
    from tvm.flex.target.catalog import CatalogProfile
    from tvm.flex.target.profiles import load_profile

    board = load_profile(base)
    cat = Catalog(tuple(entries))
    required = {ext for entry in cat.entries for ext in entry.requirements.extensions}
    if not required <= set(board.core.isa.extensions):
        raise ValueError("expected an X60-compatible profile for the requested extensions")
    for entry in cat.entries:
        if entry.is_panel:
            panel_for(entry)
    return CatalogProfile(**{**board.to_dict(), "version": 2, "catalog": cat})


def library(entries):
    """Cross-assemble the exact set of native panel ABIs requested by a profile."""
    panels = {panel_for(entry) for entry in entries}
    if any(isinstance(p, ImportedPanel) for p in panels):
        raise ValueError("supply an imported object through CPUDeployment")
    return _cached(tuple(sorted(panels, key=lambda p: p.symbol)))


@lru_cache(maxsize=16)
def _cached(panels):
    return assemble(panels)
