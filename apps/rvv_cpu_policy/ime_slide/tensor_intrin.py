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
"""Prototype for TVM v0.18.0: fuse three width taps to retain the A register pair.

This registers only on explicit request. Link ime_width3.c when building the
extern implementation. The default version reads exactly six activation rows. The guarded variant
requires a declared eight-row footprint and a correspondingly padded input.
"""
import tvm
from tvm.script import tir as T


def make_intrinsic(kind="slide"):
    if kind not in ("slide", "base", "guarded"):
        raise ValueError(kind)
    helper = {"slide": "tvm_ime_slide_width3_i8", "base": "tvm_ime_base_width3_i8",
        "guarded": "tvm_ime_guarded_width3_i8"}[kind]
    rows = 8 if kind == "guarded" else 6
    @T.prim_func
    def desc(
        A: T.Buffer((rows, 8), 'int8', strides=[T.int32(), 1], offset_factor=1),
        B: T.Buffer((3, 4, 8), 'int8', offset_factor=1),
        C: T.Buffer((4, 4), 'int32', offset_factor=1),
    ):
        with T.block('root'):
            T.reads(C[0:4, 0:4], A[0:rows, 0:8], B[0:3, 0:4, 0:8])
            T.writes(C[0:4, 0:4])
            for m, n, rx, k in T.grid(4, 4, 3, 8):
                with T.block('update'):
                    vm, vn, vrx, vk = T.axis.remap('SSRR', [m, n, rx, k])
                    C[vm, vn] = C[vm, vn] + T.cast(A[vm + vrx, vk], 'int32') * T.cast(B[vrx, vn, vk], 'int32')

    @T.prim_func
    def impl(
        A: T.Buffer((rows, 8), 'int8', strides=[T.int32(), 1], offset_factor=1),
        B: T.Buffer((3, 4, 8), 'int8', offset_factor=1),
        C: T.Buffer((4, 4), 'int32', offset_factor=1),
    ):
        with T.block('root'):
            T.reads(C[0:4, 0:4], A[0:rows, 0:8], B[0:3, 0:4, 0:8])
            T.writes(C[0:4, 0:4])
            T.evaluate(T.call_extern('int32', helper,
                A.access_ptr('r'), B.access_ptr('r'), C.access_ptr('rw'),
                T.Cast('int64', A.strides[0])))
    return desc, impl


def register(kind="slide"):
    desc, impl = make_intrinsic(kind)
    name = f"ime_{kind}_width3_4x4x8_i8"
    tvm.tir.TensorIntrin.register(name, desc, impl, override=True)
    return name
