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

"""Emit an ESP32-P4 PIE dot product only when the C kernel is materialized."""


from dataclasses import dataclass, replace
from typing import Optional

from .catalog import Catalog, builtin_catalog
from .schema import Implementation, Kernel, PIELoop


PROVIDERS = ("pie_dot_i8_v1", "pie_dot_i8_loop_v1", "pie_qacc_i8_v1")


def qacc(k, lanes, *, reduction="update", loop=None):
    """Declare one K-by-16 broadcast contraction without materializing code.

    With channel lanes weights run along the inner dimension of a KN tile.
    With position lanes the local image panel is KM and weights stay NK.
    "initialize" overwrites all lanes and must cover the whole reduction.
    "update" accepts an existing accumulator, including a partial sum.
    A PIELoop counts scalar products in its body, 16 per QACC step.
    The default uses software control with eight steps and an exact tail.
    """
    from .schema import ABI, Codegen, Instruction, Layout, Operation, Requirements

    if type(k) is not int or not 1 <= k <= (2 ** 31 - 1) // (128 * 128):
        raise ValueError("QACC needs a positive K with signed INT32 dot products")
    if reduction not in ("update", "initialize"):
        raise ValueError("use update or initialize for the QACC reduction")
    if lanes == "channels":
        op = Operation("multi_dot", 1, 16, k, "int8", "int8", "int32", reduction)
        layout = Layout(rhs_order="kn")
    elif lanes == "positions":
        op = Operation("gemv", 16, 1, k, "int8", "int8", "int32", reduction)
        layout = Layout(lhs_order="km")
    else:
        raise ValueError("QACC lanes must represent channels or positions")
    suffix = "_init" if reduction == "initialize" else ""
    if loop is not None:
        if not isinstance(loop, PIELoop):
            raise ValueError("use a PIELoop for the QACC loop")
        # Two resident register pairs are drained outside the loop.
        trips = (k - 2) // (loop.body // 16)
        if trips < 1:
            raise ValueError("QACC reduction too short for the requested loop body")
        if loop.mode == "hw" and trips > loop.limit:
            raise ValueError("QACC hardware loop exceeds iteration limit")
        suffix += f"_{loop.mode}{loop.body}"
    return Kernel(
        f"pie_i8_qacc_{lanes}{suffix}_k{k}",
        "pie",
        Instruction(op, layout),
        ABI("int8", "int8", "int32", "pointer", "void"),
        Implementation("pair", "pie_qacc_i8_v1"),
        Requirements(
            kinds=("c",), runtimes=("crt",), extensions=_extensions(loop) if loop else ("pie",)
        ),
        options=Codegen(pie=loop),
    )


def aligned_dot():
    """Update a signed dot temporary, or fall through to the bytewise loop.

    ESP GCC 15 does not expose Q0, Q1 or XACC as named register clobbers.
    Keep the entire sequence in one volatile statement. No PIE state may be
    live across the call. The port must enable PIE on the executing core.
    The two loads have post-increment zero. The output is written after all
    inputs have been consumed. The largest magnitude is 16*128*128, so
    the shift by zero cannot saturate an int32 result.
    """
    yield from r"""
#if !defined(TVM_FLEX_PIE_PORTABLE_TEST) || defined(__riscv)
#if !defined(__riscv_xespv) || __riscv_xespv < 2001000 || __riscv_xlen != 32
#error "ESP32-P4 PIE requires an RV32 xespv2p1 or newer compiler"
#endif
if ((((uintptr_t)a | (uintptr_t)b) & 15u) == 0) {
  __asm__ volatile(
      "esp.zero.xacc\n\t"
      "esp.vld.128.ip q0, %1, 0\n\t"
      "esp.vld.128.ip q1, %2, 0\n\t"
      "esp.vmulas.s8.xacc q0, q1\n\t"
      "esp.srs.s.xacc %0, %3"
      : "=cr" (dot)
      : "cr" (a), "cr" (b), "cr" (0)
      : "memory");
} else
#endif
""".strip().splitlines()


@dataclass(frozen=True)
class Choice:
    """One inspected point. A rejected point can never be materialized."""

    mode: str
    body: int
    entry: Optional[Kernel]
    reason: Optional[str]


def _reject(k, loop):
    if k < loop.body:
        return "short"
    # Bound every signed 40-bit prefix, even for (-128)*(-128).
    if k > ((1 << 39) - 1) // (128 * 128):
        return "saturation"
    if loop.mode == "hw" and k // loop.body > loop.limit:
        return "limit"
    return None


def _extensions(loop):
    return ("pie", "pie_hwloop") if loop.mode == "hw" else ("pie",)


def check_loop(entry):
    """Repeat the legality checks for untrusted, externally authored manifests."""
    loop = entry.options.pie
    if loop is None:
        raise ValueError("missing PIE loop description")
    reason = _reject(entry.instruction.op.k, loop)
    if reason:
        raise ValueError(f"unavailable PIE loop ({reason})")
    req = entry.requirements
    if req.kinds != ("c",) or req.runtimes != ("crt",) or req.extensions != _extensions(loop):
        raise ValueError("PIE loop requires C/CRT and matching extensions")


def choices(k, *, hardware_limit=None):
    """Inspect all eleven declared points without generating C or registering anything.

    The legacy kernel is a repeating 16-byte tile. Loop bodies consume a full K
    including exact vector and scalar epilogues. The HW budget bounds one invocation
    in addition to the ISA counter limit. The port must also supply state ownership.
    """
    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer")
    if hardware_limit is not None and (
        type(hardware_limit) is not int or not 1 <= hardware_limit <= 4095
    ):
        raise ValueError("hardware_limit must be an integer in 1..4095")
    base = builtin_catalog().get("pie_i8_dot16")
    points = [Choice("fixed", 16, None, "tail") if k % 16 else Choice("fixed", 16, base, None)]
    for mode in ("sw", "hw"):
        for body in (32, 64, 128, 256, 512):
            if mode == "hw" and hardware_limit is None:
                points.append(Choice(mode, body, None, "disabled"))
                continue
            loop = PIELoop(mode, body, hardware_limit if mode == "hw" else None)
            reason = _reject(k, loop)
            entry = None
            if reason is None:
                entry = replace(
                    base,
                    id=f"pie_i8_{mode}{body}_k{k}",
                    instruction=replace(base.instruction, op=replace(base.instruction.op, k=k)),
                    implementation=Implementation("kernel", "pie_dot_i8_loop_v1"),
                    options=replace(base.options, pie=loop),
                    requirements=replace(base.requirements, extensions=_extensions(loop)),
                )
            points.append(Choice(mode, body, entry, reason))
    return tuple(points)


def profile(entries, *, workers=1):
    """Freeze explicit choices in descending caller priority. No default HW enablement."""
    from ..target.catalog import CatalogProfile
    from ..target.model import Runtime
    from ..target.profiles import load_profile
    from .match import implementation_checks

    if type(workers) is not int or workers not in (1, 2):
        raise ValueError("ESP32-P4 has one or two participating cores")
    base = load_profile("esp32_p4")
    if workers == 2:
        base = replace(
            base,
            core=replace(base.core, count=2, cpu_ids=(0, 1)),
            runtimes=(Runtime("crt", "external", True),),
            provenance="FLEX ESP32-P4 pinned caller and helper",
            incomplete=("memory and toolchain limits", "silicon validation"),
        )
    entries = tuple(entries)
    for entry in entries:
        if entry.implementation.provider not in PROVIDERS or list(implementation_checks(entry)):
            raise ValueError(f"invalid PIE entry {entry.id}")
    catalog = Catalog(
        tuple(replace(e, priority=len(entries) - idx) for idx, e in enumerate(entries))
    )
    return CatalogProfile(**{**vars(base), "catalog": catalog, "version": 2})


def _bundle(elements):
    """Issue a second pair of loads before consuming the first. Never overread."""
    for start in range(0, elements, 32):
        pairs = min(2, (elements - start) // 16)
        for q in range(0, 2 * pairs, 2):
            yield f"esp.vld.128.ip q{q}, %[lhs], 16"
            yield f"esp.vld.128.ip q{q+1}, %[rhs], 16"
        for q in range(0, 2 * pairs, 2):
            yield f"esp.vmulas.s8.xacc q{q}, q{q+1}"


def _assembly(loop, tail):
    yield ".option push"
    yield ".option norvc"
    yield ".option norelax"
    yield ".p2align 2"
    yield "esp.zero.xacc"
    if loop.mode == "hw":
        yield "esp.lp.setup 0, %[left], 2f"
    else:
        yield "1:"
    yield from _bundle(loop.body)
    if loop.mode == "hw":
        # Inclusive end, two integer instructions even with the shortest body.
        yield "addi zero, zero, 0"
        yield "2: addi zero, zero, 0"
    else:
        yield "addi %[left], %[left], -1"
        yield "bnez %[left], 1b"
    yield from _bundle(tail)
    yield "esp.movx.r.xacc.l %[dot]"
    yield ".option pop"


def hardware_requirements():
    """Make the compiler extension and runtime ownership explicit for either accumulator."""
    yield "#if !defined(__riscv_xesploop)"
    yield '#error "ESP32-P4 HW loops require xesploop"'
    yield "#endif"
    yield "#if !defined(TVM_FLEX_PIE_HWLOOP_ENTER) || !defined(TVM_FLEX_PIE_HWLOOP_LEAVE)"
    yield '#error "Supply bounded HWLOOP state ownership on the executing core"'
    yield "#endif"


def loop_dot(entry):
    """Full-K signed dot with guarded operands and a modulo-2**32 update.

    Pointers, count, Q registers and XACC are private to the inline assembly.
    The read-write operands must be distinct even when the caller passes a==b.
    A device build may never bypass the extension or state checks via the test flag.
    """
    check_loop(entry)
    loop = entry.options.pie
    k = entry.instruction.op.k
    count, tail = divmod(k, loop.body)
    yield "uint32_t bits = (uint32_t)acc;"
    yield "unsigned first = 0;"
    yield "#if !defined(TVM_FLEX_PIE_PORTABLE_TEST) || defined(__riscv)"
    yield "#if !defined(__riscv_xespv) || __riscv_xespv < 2001000 || __riscv_xlen != 32"
    yield '#error "ESP32-P4 PIE requires an RV32 xespv2p1 or newer compiler"'
    yield "#endif"
    if loop.mode == "hw":
        yield from hardware_requirements()
    yield "if ((((uintptr_t)a | (uintptr_t)b) & 15u) == 0) {"
    yield "  const int8_t *lhs = a, *rhs = b;"
    yield f"  unsigned left = {count}u;"
    yield "  uint32_t dot;"
    if loop.mode == "hw":
        yield "  TVM_FLEX_PIE_HWLOOP_ENTER();"
    yield "  __asm__ volatile("
    for insn in _assembly(loop, tail - tail % 16):
        yield f'    "{insn}\\n\\t"'
    yield '    : [lhs] "+&cr"(lhs), [rhs] "+&cr"(rhs), [left] "+&cr"(left), [dot] "=&cr"(dot)'
    yield '    : : "memory");'
    if loop.mode == "hw":
        yield "  TVM_FLEX_PIE_HWLOOP_LEAVE();"
    yield "  bits += dot;"
    yield f"  first = {k-k%16}u;"
    yield "}"
    yield "#endif"
    yield f"for (unsigned i = first; i < {k}u; ++i) {{"
    yield "  bits += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);"
    yield "}"
    yield "__builtin_memcpy(&acc, &bits, sizeof(acc));"
    yield "return acc;"
