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

"""Signed IME1 update for X60 (VLEN = 256). Assembled separately on the deployment board."""

import hashlib

SYMBOL = "flex_ime1_i8_4x4x8_v1"


def assembly():
    """Return GNU assembly for a contiguous MK, NK, MN pointer ABI."""
    return f""".text
.option push
.option norelax
.p2align 2
.globl {SYMBOL}
.type {SYMBOL}, @function
{SYMBOL}:
    vsetvli t0, zero, e32, m2, ta, ma
    vle32.v v8, (a2)
    vsetvli t0, zero, e8, m1, ta, ma
    vle8.v v0, (a0)
    vle8.v v4, (a1)
    vmadot v8, v0, v4
    vsetvli t0, zero, e32, m2, ta, ma
    vse32.v v8, (a2)
    ret
.size {SYMBOL}, .-{SYMBOL}
.option pop
.section .note.GNU-stack,"",@progbits
"""


# This version of the library is pinned to one checked, relocation-free
# object. Use GNU as 2.42 on the Muse with -march=rv64gcv -mabi=lp64d.
# The complete ELF is identified, including its calling convention and symbol.
OBJECT_SHA256 = "8a394dd92bbcb2a120bd47816b596ebea9dd306bd6c6269431af9874173e526c"


def object_digest(data):
    """Only enable this provider for the independently validated native object."""
    if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != OBJECT_SHA256:
        raise ValueError(f"expected the verified {SYMBOL} object ({OBJECT_SHA256})")
    return OBJECT_SHA256
