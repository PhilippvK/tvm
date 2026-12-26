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
