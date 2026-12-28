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

"""Trusted C providers. All names, dimensions and annotations originate in validated records."""

import re
from .match import implementation_checks

_CTYPES = {"int8": "int8_t", "float32": "float", "int32": "int32_t"}


def _hints(options):
    parts = []
    for field, hint in (
        ("unroll", "unroll_count"),
        ("vectorize", "vectorize_width"),
        ("interleave", "interleave_count"),
    ):
        size = getattr(options, field)
        if size:
            parts.append(f"{hint}({size})")
    if parts:
        yield "#ifdef __clang__"
        yield "#pragma clang loop " + " ".join(parts)
        yield "#endif"


def _sum_lines(kernel):
    op = kernel.instruction.op
    out = _CTYPES[op.accumulator]
    fixed = kernel.implementation.mode == "fixed"
    for j in range(op.n):
        acc = f"v{j}"
        initial = "acc" if kernel.abi.passing == "value" else f"acc[{j}]"
        yield f"{out} {acc} = {initial};"

        def term(index):
            return f"{acc} += ({out})a[{index}] * ({out})b[{j*op.k} + {index}];"

        if fixed or kernel.options.explicit_unroll:
            for i in range(op.k):
                yield term(i)
        else:
            yield from _hints(kernel.options)
            yield f"for (int i = 0; i < {op.k}; ++i) {{"
            yield "  " + term("i")
            yield "}"
        yield f"return {acc};" if kernel.abi.passing == "value" else f"acc[{j}] = {acc};"


def _int8_dot_lines(kernel):
    """Use the same bounded reduction for portable dots and unaligned PIE operands."""
    k = kernel.instruction.op.k
    yield "int32_t dot;"
    if kernel.implementation.provider == "pie_dot_i8_v1":
        from .pie import aligned_dot

        yield from aligned_dot()
    yield "{"
    yield "  dot = 0;"
    if kernel.options.explicit_unroll:
        for index in range(k):
            yield f"  dot += (int32_t)a[{index}] * (int32_t)b[{index}];"
    else:
        yield from _hints(kernel.options)
        yield f"  for (int i = 0; i < {k}; ++i) {{"
        yield "    dot += (int32_t)a[i] * (int32_t)b[i];"
        yield "  }"
    yield "}"
    # A complete dot fits in int32. Preserve the low 32 bits of the update
    # even if a caller supplies an initial accumulator near an integer limit.
    yield "uint32_t bits = (uint32_t)acc + (uint32_t)dot;"
    yield "__builtin_memcpy(&acc, &bits, sizeof(acc));"
    yield "return acc;"


def _smlad_lines():
    # The low and high halfwords are explicitly sign extended. No aligned
    # word loads, implementation-defined right shifts or aliasing tricks.
    for ptr in ("a", "b"):
        yield (
            f"uint32_t {ptr}2 = (uint32_t)(uint16_t)(int16_t){ptr}[0] | "
            f"((uint32_t)(uint16_t)(int16_t){ptr}[1] << 16);"
        )
    yield "return __builtin_arm_smlad(a2, b2, acc);"


def _rvv_multi_lines():
    # Packed B stores four contiguous K elements per output channel.
    # Lanes represent output channels. Widen *before* each multiply so
    # several (-128)*(-128) terms cannot overflow a 16-bit intermediate.
    yield "vint32m1_t sum = __riscv_vle32_v_i32m1(acc, 4);"
    for k in range(4):
        yield f"vint8mf4_t w{k} = __riscv_vlse8_v_i8mf4(b + {k}, 4, 4);"
        yield f"vint16mf2_t wide{k} = __riscv_vsext_vf2_i16mf2(w{k}, 4);"
        yield f"sum = __riscv_vwmacc_vx_i32m1(sum, (int16_t)a[{k}], wide{k}, 4);"
    yield "__riscv_vse32_v_i32m1(acc, sum, 4);"


def _ime1_lines():
    # Keep the leaf ABI independent of matrix dimensions. Only the small
    # noncompact row slices need gathering. The weights arrive prepacked.
    from .ime1 import SYMBOL

    yield "int8_t tile_a[32] __attribute__((aligned(32)));"
    yield "int32_t tile_c[16] __attribute__((aligned(32)));"
    for row in range(4):
        yield f"__builtin_memcpy(tile_a + {row*8}, a + {row} * lda, 8);"
        yield f"__builtin_memcpy(tile_c + {row*4}, acc + {row} * ldc, 4 * sizeof(*acc));"
    yield f"{SYMBOL}(tile_a, b, tile_c);"
    for row in range(4):
        yield f"__builtin_memcpy(acc + {row} * ldc, tile_c + {row*4}, 4 * sizeof(*acc));"


def source_code(kernel, symbol, *, external=False):
    """Emit one guarded definition. Match the typed pointer ABI used by TVM C forward declarations."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol):
        raise ValueError(f"invalid C symbol {symbol!r}")
    errors = list(implementation_checks(kernel))
    if errors:
        raise ValueError(f"{kernel.id}: {errors[0].detail}")
    if kernel.implementation.provider in ("x60_panel_v1", "x60_import_v1"):
        raise ValueError("X60 panels use native objects in grouped lowering")
    abi = kernel.abi
    value = abi.passing == "value"
    out = _CTYPES[abi.accumulator]
    args = {
        "a": f"{_CTYPES[abi.lhs]}* a_ptr",
        "b": f"{_CTYPES[abi.rhs]}* b_ptr",
        "lda": "int64_t lda",
        "ldc": "int64_t ldc",
        "acc": f"{out} acc" if value else f"{out}* acc",
    }
    signature = ", ".join(args[name] for name in abi.order)
    guard = f"TVM_FLEX_DEFINED_{symbol}"
    prefix = "" if external else "static "
    if kernel.options.inline == "never":
        prefix += "__attribute__((noinline)) "
    elif kernel.options.inline == "always":
        prefix += "__attribute__((always_inline)) " + ("" if external else "inline ")
    provider = kernel.implementation.provider
    lines = [
        "",
        f"#ifndef {guard}",
        f"#define {guard}",
        "#include <stdint.h>",
        *(["#include <riscv_vector.h>"] if provider == "rvv_multi_i8_v1" else []),
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
    ]
    if provider == "ime1_gemm_i8_v1":
        from .ime1 import OBJECT_SHA256, SYMBOL

        lines.append(f"/* Native object SHA256 {OBJECT_SHA256} */")
        lines.append(f"extern void {SYMBOL}(const int8_t*, const int8_t*, int32_t*);")
    lines.append(f"{prefix}{out if value else 'void'} {symbol}({signature}) {{")
    for name, dtype in (("a", abi.lhs), ("b", abi.rhs)):
        t = _CTYPES[dtype]
        lines.append(f"  const {t}* {name} = {name}_ptr;")
    if kernel.leaf is not None:
        from .library import body as generate

        body = generate(kernel)
    elif provider == "ime1_gemm_i8_v1":
        body = _ime1_lines()
    elif provider == "rvv_multi_i8_v1":
        body = _rvv_multi_lines()
    elif provider == "pie_qacc_i8_v1":
        from .qacc import generate

        body = generate(kernel.instruction.op, kernel.options.pie)
    elif provider == "pie_dot_i8_loop_v1":
        from .pie import loop_dot

        body = loop_dot(kernel)
    elif provider in ("dot_i8_loop_v1", "pie_dot_i8_v1"):
        body = _int8_dot_lines(kernel)
    elif provider == "arm_smlad_v1":
        body = _smlad_lines()
    else:
        body = _sum_lines(kernel)
    lines.extend("  " + stmt for stmt in body)
    lines.extend(["}", "#ifdef __cplusplus", "}", "#endif", "#endif", ""])
    return "\n".join(lines)
