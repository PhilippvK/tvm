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

"""Fixed-size INT8 update adapters. Applications opt into these explicitly."""

from pathlib import Path
from tvm.flex.intrin import (
    ABI,
    Catalog,
    Codegen,
    Implementation,
    Instruction,
    Kernel,
    Layout,
    Leaf,
    Machine,
    Native,
    Operation,
    Requirements,
)
from tvm.flex.intrin.library import bind
from tvm.flex.intrin.native import NativeCode
from . import ime1


def _rvv_multi_lines(entry):
    # Packed B stores four contiguous K elements per output channel.
    # Lanes represent output channels. Widen *before* each multiply so
    # several (-128)*(-128) terms cannot overflow a 16-bit intermediate.
    yield "vint32m1_t sum = __riscv_vle32_v_i32m1(acc, 4);"
    for k in range(4):
        yield f"vint8mf4_t w{k} = __riscv_vlse8_v_i8mf4(b + {k}, 4, 4);"
        yield f"vint16mf2_t wide{k} = __riscv_vsext_vf2_i16mf2(w{k}, 4);"
        yield f"sum = __riscv_vwmacc_vx_i32m1(sum, (int16_t)a[{k}], wide{k}, 4);"
    yield "__riscv_vse32_v_i32m1(acc, sum, 4);"


def _ime1_lines(entry):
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


def _headers(entry):
    return ("#include <riscv_vector.h>",), ()


def _extern(entry):
    return (), (
        f"/* Native object SHA256 {entry.object_sha256} */",
        f"extern void {entry.native.symbol}(const int8_t*, const int8_t*, int32_t*);",
    )


def _verify(entries, payload):
    ime1.object_digest(payload)


def catalog():
    """Supply the original strided 4×4×8 update and the widening 1×4×4 update."""
    arch = Machine(arch="riscv", xlen=64, endian="little", triple="riscv64-unknown-linux-gnu")
    common = dict(mabi="lp64d", mattr=("+v", "+f", "+d"), pool_extensions=("rvv",))
    matrix = Kernel(
        "ime1_i8_4x4x8",
        "ime1",
        Instruction(
            Operation("gemm", 4, 4, 8, "int8", "int8", "int32", "update"), Layout(strides="strided")
        ),
        ABI("int8", "int8", "int32", "pointer", "void", ("a", "b", "acc", "lda", "ldc")),
        Implementation("kernel", "ime1_gemm_i8_v1"),
        Requirements(kinds=("llvm",), runtimes=("cpp",), extensions=("rvv", "ime1")),
        options=Codegen(inline="never"),
        leaf=Leaf(
            machine=arch,
            native=Native(
                tile=(4, 4, 8),
                library="ime1",
                symbol=ime1.SYMBOL,
                vector_bytes=32,
                required_call=ime1.SYMBOL,
                **common,
            ),
        ),
        object_sha256=ime1.OBJECT_SHA256,
    )
    vector = Kernel(
        "rvv_i8_multi4",
        "rvv",
        Instruction(Operation("multi_dot", 1, 4, 4, "int8", "int8", "int32", "update")),
        ABI("int8", "int8", "int32", "pointer", "void"),
        Implementation("kernel", "rvv_multi_i8_v1"),
        Requirements(kinds=("llvm",), runtimes=("cpp",), extensions=("rvv",)),
        options=Codegen(inline="never"),
        leaf=Leaf(
            machine=arch,
            native=Native(
                tile=(1, 4, 1),
                min_vector_bytes=16,
                allow_serial=True,
                required_call="llvm.riscv.vwmacc.",
                **common,
            ),
        ),
    )
    source = Path(__file__).read_bytes()
    return Catalog(
        (
            bind(
                matrix,
                NativeCode(_ime1_lines, _extern, verify=_verify),
                source=source + Path(ime1.__file__).read_bytes(),
            ),
            bind(vector, NativeCode(_rvv_multi_lines, _headers), source=source),
        )
    )


def profile(base="muse_pi_pro"):
    """Build a snapshot after installing the trusted local update adapters."""
    from .x60 import profile as snapshot

    return snapshot(base, catalog().entries)
