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

"""Generate a complete signed QACC reduction for the ESP32-P4.

The two mappings follow Espressif ESP-NN's 16-position and OC16 kernels,
revision 01a078669fa1d11576e79046a7fd14e7aba1f8dd, Apache-2.0. See
src/convolution/esp_nn_conv_{riscv_pie,oc16_riscv_pie}.c and the QACC
load/store conventions in src/common/common_functions.h (Espressif Systems).
The accumulator pointer is write-only for a full initialization. Use
software control, no reads past the K tile and no implicit register arguments.
"""


def _step(q, *, first=False):
    """Refill a consumed vector and its broadcast byte in the same register pair."""
    if first:
        yield f"esp.vld.128.ip q{q}, %[v], 16"
    else:
        yield f"esp.vmulas.s8.qacc.ld.ip q{q}, %[v], 16, q{q}, q{q+1}"
    yield f"esp.vldbc.8.xp q{q+1}, %[s], %[one]"


def _transfer(op):
    for half in ("l.l", "l.h", "h.l", "h.h"):
        step = 0 if half == "h.h" else 16
        yield f"esp.{op}.qacc.{half}.128.ip %[p], {step}"


def _instructions(k, count, tail, update, steps, hardware):
    if hardware:
        # Preserve a linker alignment relocation before suppressing relaxation.
        yield ".balign 4"
    yield ".option push"
    yield ".option norvc"
    yield ".option norelax" if hardware else ".p2align 2"
    yield "esp.zero.qacc"
    if update:
        yield from _transfer("ld")
        yield "addi %[p], %[p], -48"
    yield from _step(0, first=True)
    if k > 1:
        yield from _step(2, first=True)
    if count:
        yield "esp.lp.setup 0, %[count], 2f" if hardware else "1:"
        for q in (0, 2) * (steps // 2):
            yield from _step(q)
        if hardware:
            # ESP-IDF #19025. Inclusive integer end, at least six 32-bit
            # body instructions, no compressed or coprocessor instruction last.
            if steps == 2:
                yield "addi zero, zero, 0"
            yield "2: addi zero, zero, 0"
        else:
            yield "addi %[count], %[count], -1"
            yield "bnez %[count], 1b"
    for i in range(tail):
        yield from _step(2 * (i % 2))
    # Drain the last one or two resident taps without speculative loads.
    if k > 1:
        yield "esp.vmulas.s8.qacc q2, q3"
    yield "esp.vmulas.s8.qacc q0, q1"
    yield from _transfer("st")
    yield ".option pop"


def generate(op, loop=None):
    """Only vector loads and QACC transfers need 16-byte alignment."""
    k = op.k
    update = op.reduction == "update"
    steps = loop.body // 16 if loop else 8
    hardware = loop is not None and loop.mode == "hw"
    count, tail = divmod(max(0, k - 2), steps)
    vector, scalar = ("b", "a") if op.n == 16 else ("a", "b")
    yield f"const int8_t* vector = {vector};"
    yield f"const int8_t* scalar = {scalar};"
    yield "#if !defined(TVM_FLEX_PIE_PORTABLE_TEST) || defined(__riscv)"
    yield "#if !defined(__riscv_xespv) || __riscv_xespv < 2001000 || __riscv_xlen != 32"
    yield '#error "ESP32-P4 PIE needs RV32 xespv2p1 or newer"'
    yield "#endif"
    if hardware:
        from .pie import hardware_requirements

        yield from hardware_requirements()
    yield "if ((((uintptr_t)vector | (uintptr_t)acc) & 15u) == 0) {"
    # PIE encodes only x8..x15 and x24..x31 for its addressing operands.
    # Use distinct call-clobbered registers, even under high register pressure.
    yield '  register int32_t* p __asm__("x29") = acc;'
    yield '  register const int8_t* v __asm__("x30") = vector;'
    yield '  register const int8_t* s __asm__("x31") = scalar;'
    yield '  register unsigned one __asm__("x28") = 1u;'
    if count:
        yield f"  unsigned count = {count}u;"
    if hardware:
        yield "  TVM_FLEX_PIE_HWLOOP_ENTER();"
    yield "  __asm__ volatile("
    for insn in _instructions(k, count, tail, update, steps, hardware):
        yield f'    "{insn}\\n\\t"'
    outputs = '[v] "+&r"(v), [s] "+&r"(s), [p] "+&r"(p)'
    if count:
        outputs += ', [count] "+&r"(count)'
    yield "    : " + outputs
    yield '    : [one] "r"(one) : "memory");'
    if hardware:
        yield "  TVM_FLEX_PIE_HWLOOP_LEAVE();"
    yield "  return;"
    yield "}"
    yield "#endif"
    yield "for (int lane = 0; lane < 16; ++lane) {"
    initial = "(uint32_t)acc[lane]" if update else "0u"
    yield f"  uint32_t bits = {initial};"
    yield f"  for (int r = 0; r < {k}; ++r) {{"
    yield "    bits += (uint32_t)((int32_t)vector[16*r + lane] * (int32_t)scalar[r]);"
    yield "  }"
    yield "  __builtin_memcpy(acc + lane, &bits, sizeof(bits));"
    yield "}"
