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
