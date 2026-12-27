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

"""PIE transforms around a 16-position QACC tile on the ESP32-P4.

The byte permutations follow ESP-NN's im2col_stage_lanes16 and tile store
(Espressif Systems, Apache-2.0, revision 01a078669fa1d11576e79046a7fd14e7aba1f8dd,
src/convolution/esp_nn_conv_riscv_pie.c). All pointers are local to the
call. No vector or accumulator state is live between assembly statements.
"""

# Interleave groups of 1, 2 and 4 bytes, then visit the registers in
# bit-reversed order. Each half-register is one column of eight bytes.
BUTTERFLY = tuple((w, tuple((r, r + w) for r in range(8) if not r & w)) for w in (1, 2, 4))
ORDER = (0, 4, 2, 6, 1, 5, 3, 7)


def _zip_instructions():
    for q in range(8):
        yield f"mv x30, %[r{q}]"
        yield f"esp.vld.128.ip q{q}, x30, 0"
    for width, pairs in BUTTERFLY:
        for i, j in pairs:
            yield f"esp.vzip.{8*width} q{i}, q{j}"
    yield "mv x31, %[dst]"
    yield "mv x28, %[stride]"
    for q in ORDER:
        for half in ("l", "h"):
            yield f"esp.vst.{half}.64.xp q{q}, x31, x28"


def _asm(lines):
    body = [".option push", ".option norvc", ".p2align 2", *lines, ".option pop"]
    return "\n".join(f'      "{line}\\n\\t"' for line in body)


def transpose():
    """Write dst[channel * stride + lane] = row[lane][channel]."""
    rows = ", ".join(f"const int8_t* r{q}" for q in range(8))
    operands = ",\n        ".join(f'[r{q}] "r"(r{q})' for q in range(8))
    addresses = " | ".join(f"(uintptr_t)r{q}" for q in range(8))
    copies = "\n".join(f"    dst[i * stride + {q}] = r{q}[i];" for q in range(8))
    return f"""
#ifndef TVM_FLEX_PIE_ZIP8X16
#define TVM_FLEX_PIE_ZIP8X16
#include <stdint.h>
static inline __attribute__((always_inline)) void flex_pie_zip8x16(
    int8_t* dst, int32_t stride, {rows}) {{
#if !defined(TVM_FLEX_PIE_PORTABLE_TEST) || defined(__riscv)
  if ((({addresses}) & 15u) == 0 && (((uintptr_t)dst | (uintptr_t)stride) & 7u) == 0) {{
    __asm__ volatile(
{_asm(_zip_instructions())}
      :
      : [dst] "r"(dst), [stride] "r"(stride),
        {operands}
      : "x28", "x30", "x31", "memory");
    return;
  }}
#endif
  for (int i = 0; i < 16; ++i) {{
{copies}
  }}
}}
#endif
"""


def pack_symbol(pad):
    return f"flex_pie_pack8x16_z{pad+128}"


def pack(pad):
    """Select padding without constructing an invalid input pointer."""
    symbol = pack_symbol(pad)
    guard = symbol.upper()
    offsets = ", ".join(f"int32_t i{q}" for q in range(8))
    rows = ",\n      ".join(f"i{q} < 0 ? padding : src + i{q}" for q in range(8))
    padding = ", ".join([str(pad)] * 16)
    return f"""
#ifndef TVM_{guard}
#define TVM_{guard}
static inline __attribute__((always_inline)) void {symbol}(
    int8_t* src, int8_t* dst, {offsets}) {{
  static const int8_t padding[16] __attribute__((aligned(16))) = {{{padding}}};
  flex_pie_zip8x16(dst, 16,
      {rows});
}}
#endif
"""


def _products():
    """Issue batches of four signed-high products and overlap the next loads."""
    for group in range(4):

        def registers(block):
            return [f"%[t{i + 4*(block%2)}]" for i in range(4)]

        current = registers(group)
        if group == 0:
            for lane, reg in enumerate(current):
                yield f"lw {reg}, {4*lane}(%[acc])"
        for reg in current:
            yield f"esp.addx2 {reg}, %[bias2], {reg}"
        for reg in current:
            yield f"mulhsu {reg}, {reg}, %[mult2]"
        if group < 3:
            for lane, reg in enumerate(registers(group + 1)):
                yield f"lw {reg}, {16*(group+1)+4*lane}(%[acc])"
        for lane, reg in enumerate(current):
            yield f"sw {reg}, {16*group+4*lane}(%[acc])"


def _narrow():
    """Use one shift per output channel and pack sixteen saturated bytes."""
    yield "mv x30, %[shift]"
    yield "esp.movx.w.sar x30"
    yield "mv x30, %[round]"
    yield "esp.vldbc.32.ip q5, x30, 0"
    yield "esp.zero.q q4"
    yield "li x28, -128"
    yield "li x29, 127"
    yield "mv x30, %[acc]"
    yield "mv x31, %[out]"
    for pair in ((0, 1), (2, 3)):
        for q in pair:
            yield f"esp.vld.128.ip q{q}, x30, 16"
        for q in pair:
            yield f"esp.vcmp.lt.s32 q{6+q%2}, q{q}, q4"
        for _ in range(2):
            for q in pair:
                yield f"esp.vadd.s32 q{q}, q{q}, q{6+q%2}"
        for q in pair:
            yield f"esp.vadd.s32 q{q}, q{q}, q5"
        for q in pair:
            yield f"esp.vsr.s32 q{q}, q{q}"
        for q in pair:
            yield f"esp.vsat.s32 q{q}, q{q}, x28, x29"
    yield "esp.vunzip.16 q0, q1"
    yield "esp.vunzip.16 q2, q3"
    yield "esp.vunzip.8 q0, q2"
    yield "esp.vst.128.ip q0, x31, 0"


def _vector():
    outputs = ", ".join(f'[t{i}] "=&r"(t{i})' for i in range(8))
    return f"""
#if !defined(TVM_FLEX_PIE_PORTABLE_TEST) || defined(__riscv)
  if ((((uintptr_t)acc | (uintptr_t)out) & 15u) == 0) {{
    int32_t t0,t1,t2,t3,t4,t5,t6,t7;
    __asm__ volatile(
{_asm(_products())}
      : {outputs}
      : [acc] "r"(acc), [bias2] "r"(bias2), [mult2] "r"(mult2)
      : "memory");
    __asm__ volatile(
{_asm(_narrow())}
      :
      : [acc] "r"(acc), [out] "r"(out), [shift] "r"(bits), [round] "r"(&rnd)
      : "x28", "x29", "x30", "x31", "memory");
    return;
  }}
#endif
"""


def epilogue(*, vector):
    """Emit the proven two-round Q31 epilogue for one full position tile.

    As in ESP-NN's esp_nn_conv_tile_requant_riscv_pie.h, use scalar
    signed-by-unsigned high products followed by vector rounding. The
    caller proves |acc| + |bias| < 2**29, 1 <= s <= 21 and signed byte
    zero points. The rounding constant including the output zero point
    has magnitude below 2**30. Both additions fit signed INT32. The
    vector implementation reuses the dead accumulator as scratch.
    """
    name = "vector" if vector else "hoisted"
    stride = "" if vector else "int32_t stride, "
    index = "i" if vector else "i * stride"
    guard = f"TVM_FLEX_PIE_{name.upper()}16"
    scatter = ""
    if vector:
        rows = ", ".join(f"src + {i*16}" for i in range(8))
        scatter = f"""
static inline void flex_pie_scatter8(int8_t* src, int8_t* dst, int32_t stride) {{
  flex_pie_zip8x16(dst, stride, {rows});
}}
"""
    return f"""
#ifndef {guard}
#define {guard}
#include <stdint.h>
static inline __attribute__((always_inline)) void flex_pie_{name}16(
    int32_t* acc, int8_t* out, {stride}int32_t bias, int32_t mult, int32_t s, int32_t z) {{
  const int32_t bias2 = bias * 2;
  const uint32_t mult2 = (uint32_t)mult * 2u;
  const int32_t bits = s + 1;
  const int32_t rnd = 1 + (1 << s) + z * (1 << bits);
{_vector() if vector else ""}
  for (int i = 0; i < 16; ++i) {{
    int32_t x2 = acc[i] * 2 + bias2;
    int32_t high = (int32_t)(((int64_t)x2 * mult2) >> 32);
    int32_t code = (high - 2 * (high < 0) + rnd) >> bits;
    out[{index}] = (int8_t)(code < -128 ? -128 : code > 127 ? 127 : code);
  }}
}}
{scatter}
#endif
"""
