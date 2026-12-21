/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
.text
.balign 16
.global ime_u8_4x4
.type ime_u8_4x4, @function
ime_u8_4x4:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_u8_4x4:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a1, 0
  vle8.v v1, (t0)
  vmadotus v8, v0, v1
  addi a0, a0, 32
  addi a1, a1, 32
  addi a3, a3, -1
  bnez a3, .Lloop_ime_u8_4x4
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  ret
.size ime_u8_4x4, .-ime_u8_4x4

.balign 16
.global ime_u8_4x16
.type ime_u8_4x16, @function
ime_u8_4x16:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_u8_4x16:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a1, 0
  vle8.v v1, (t0)
  addi t0, a1, 32
  vle8.v v2, (t0)
  addi t0, a1, 64
  vle8.v v3, (t0)
  addi t0, a1, 96
  vle8.v v4, (t0)
  vmadotus v8, v0, v1
  vmadotus v10, v0, v2
  vmadotus v12, v0, v3
  vmadotus v14, v0, v4
  addi a0, a0, 32
  addi a1, a1, 128
  addi a3, a3, -1
  bnez a3, .Lloop_ime_u8_4x16
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v10, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v10, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v11, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v11, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v12, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v12, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v13, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v13, 4
  vse32.v v0, (t0)
  addi t0, t1, 48
  vse32.v v14, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v14, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v15, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v15, 4
  vse32.v v0, (t0)
  ret
.size ime_u8_4x16, .-ime_u8_4x16

.balign 16
.global ime_u8_8x16
.type ime_u8_8x16, @function
ime_u8_8x16:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  vmv.v.i v16, 0
  vmv.v.i v18, 0
  vmv.v.i v20, 0
  vmv.v.i v22, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_u8_8x16:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a0, 32
  vle8.v v1, (t0)
  addi t0, a1, 0
  vle8.v v2, (t0)
  addi t0, a1, 32
  vle8.v v3, (t0)
  addi t0, a1, 64
  vle8.v v4, (t0)
  addi t0, a1, 96
  vle8.v v5, (t0)
  vmadotus v8, v0, v2
  vmadotus v10, v0, v3
  vmadotus v12, v0, v4
  vmadotus v14, v0, v5
  vmadotus v16, v1, v2
  vmadotus v18, v1, v3
  vmadotus v20, v1, v4
  vmadotus v22, v1, v5
  addi a0, a0, 64
  addi a1, a1, 128
  addi a3, a3, -1
  bnez a3, .Lloop_ime_u8_8x16
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v10, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v10, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v11, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v11, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v12, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v12, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v13, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v13, 4
  vse32.v v0, (t0)
  addi t0, t1, 48
  vse32.v v14, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v14, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v15, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v15, 4
  vse32.v v0, (t0)
  add t1, t1, t2
  addi t0, t1, 0
  vse32.v v16, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v16, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v17, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v17, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v18, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v18, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v19, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v19, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v20, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v20, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v21, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v21, 4
  vse32.v v0, (t0)
  addi t0, t1, 48
  vse32.v v22, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v22, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v23, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v23, 4
  vse32.v v0, (t0)
  ret
.size ime_u8_8x16, .-ime_u8_8x16

.balign 16
.global ime_u8_12x12
.type ime_u8_12x12, @function
ime_u8_12x12:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  vmv.v.i v16, 0
  vmv.v.i v18, 0
  vmv.v.i v20, 0
  vmv.v.i v22, 0
  vmv.v.i v24, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_u8_12x12:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a0, 32
  vle8.v v1, (t0)
  addi t0, a0, 64
  vle8.v v2, (t0)
  addi t0, a1, 0
  vle8.v v3, (t0)
  addi t0, a1, 32
  vle8.v v4, (t0)
  addi t0, a1, 64
  vle8.v v5, (t0)
  vmadotus v8, v0, v3
  vmadotus v10, v0, v4
  vmadotus v12, v0, v5
  vmadotus v14, v1, v3
  vmadotus v16, v1, v4
  vmadotus v18, v1, v5
  vmadotus v20, v2, v3
  vmadotus v22, v2, v4
  vmadotus v24, v2, v5
  addi a0, a0, 96
  addi a1, a1, 96
  addi a3, a3, -1
  bnez a3, .Lloop_ime_u8_12x12
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v10, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v10, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v11, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v11, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v12, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v12, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v13, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v13, 4
  vse32.v v0, (t0)
  add t1, t1, t2
  addi t0, t1, 0
  vse32.v v14, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v14, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v15, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v15, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v16, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v16, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v17, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v17, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v18, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v18, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v19, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v19, 4
  vse32.v v0, (t0)
  add t1, t1, t2
  addi t0, t1, 0
  vse32.v v20, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v20, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v21, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v21, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v22, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v22, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v23, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v23, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v24, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v24, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v25, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v25, 4
  vse32.v v0, (t0)
  ret
.size ime_u8_12x12, .-ime_u8_12x12

.balign 16
.global ime_i8_4x4
.type ime_i8_4x4, @function
ime_i8_4x4:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_i8_4x4:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a1, 0
  vle8.v v1, (t0)
  vmadot v8, v0, v1
  addi a0, a0, 32
  addi a1, a1, 32
  addi a3, a3, -1
  bnez a3, .Lloop_ime_i8_4x4
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  ret
.size ime_i8_4x4, .-ime_i8_4x4

.balign 16
.global ime_i8_4x16
.type ime_i8_4x16, @function
ime_i8_4x16:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_i8_4x16:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a1, 0
  vle8.v v1, (t0)
  addi t0, a1, 32
  vle8.v v2, (t0)
  addi t0, a1, 64
  vle8.v v3, (t0)
  addi t0, a1, 96
  vle8.v v4, (t0)
  vmadot v8, v0, v1
  vmadot v10, v0, v2
  vmadot v12, v0, v3
  vmadot v14, v0, v4
  addi a0, a0, 32
  addi a1, a1, 128
  addi a3, a3, -1
  bnez a3, .Lloop_ime_i8_4x16
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v10, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v10, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v11, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v11, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v12, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v12, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v13, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v13, 4
  vse32.v v0, (t0)
  addi t0, t1, 48
  vse32.v v14, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v14, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v15, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v15, 4
  vse32.v v0, (t0)
  ret
.size ime_i8_4x16, .-ime_i8_4x16

.balign 16
.global ime_i8_8x16
.type ime_i8_8x16, @function
ime_i8_8x16:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  vmv.v.i v16, 0
  vmv.v.i v18, 0
  vmv.v.i v20, 0
  vmv.v.i v22, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_i8_8x16:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a0, 32
  vle8.v v1, (t0)
  addi t0, a1, 0
  vle8.v v2, (t0)
  addi t0, a1, 32
  vle8.v v3, (t0)
  addi t0, a1, 64
  vle8.v v4, (t0)
  addi t0, a1, 96
  vle8.v v5, (t0)
  vmadot v8, v0, v2
  vmadot v10, v0, v3
  vmadot v12, v0, v4
  vmadot v14, v0, v5
  vmadot v16, v1, v2
  vmadot v18, v1, v3
  vmadot v20, v1, v4
  vmadot v22, v1, v5
  addi a0, a0, 64
  addi a1, a1, 128
  addi a3, a3, -1
  bnez a3, .Lloop_ime_i8_8x16
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v10, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v10, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v11, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v11, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v12, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v12, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v13, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v13, 4
  vse32.v v0, (t0)
  addi t0, t1, 48
  vse32.v v14, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v14, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v15, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v15, 4
  vse32.v v0, (t0)
  add t1, t1, t2
  addi t0, t1, 0
  vse32.v v16, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v16, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v17, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v17, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v18, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v18, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v19, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v19, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v20, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v20, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v21, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v21, 4
  vse32.v v0, (t0)
  addi t0, t1, 48
  vse32.v v22, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v22, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v23, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v23, 4
  vse32.v v0, (t0)
  ret
.size ime_i8_8x16, .-ime_i8_8x16

.balign 16
.global ime_i8_12x12
.type ime_i8_12x12, @function
ime_i8_12x12:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  vmv.v.i v16, 0
  vmv.v.i v18, 0
  vmv.v.i v20, 0
  vmv.v.i v22, 0
  vmv.v.i v24, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_i8_12x12:
  addi t0, a0, 0
  vle8.v v0, (t0)
  addi t0, a0, 32
  vle8.v v1, (t0)
  addi t0, a0, 64
  vle8.v v2, (t0)
  addi t0, a1, 0
  vle8.v v3, (t0)
  addi t0, a1, 32
  vle8.v v4, (t0)
  addi t0, a1, 64
  vle8.v v5, (t0)
  vmadot v8, v0, v3
  vmadot v10, v0, v4
  vmadot v12, v0, v5
  vmadot v14, v1, v3
  vmadot v16, v1, v4
  vmadot v18, v1, v5
  vmadot v20, v2, v3
  vmadot v22, v2, v4
  vmadot v24, v2, v5
  addi a0, a0, 96
  addi a1, a1, 96
  addi a3, a3, -1
  bnez a3, .Lloop_ime_i8_12x12
  vsetivli t0, 4, e32, m1, ta, ma
  slli a4, a4, 2
  slli t2, a4, 2
  mv t1, a2
  addi t0, t1, 0
  vse32.v v8, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v8, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v9, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v9, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v10, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v10, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v11, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v11, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v12, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v12, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v13, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v13, 4
  vse32.v v0, (t0)
  add t1, t1, t2
  addi t0, t1, 0
  vse32.v v14, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v14, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v15, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v15, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v16, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v16, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v17, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v17, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v18, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v18, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v19, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v19, 4
  vse32.v v0, (t0)
  add t1, t1, t2
  addi t0, t1, 0
  vse32.v v20, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v20, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v21, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v21, 4
  vse32.v v0, (t0)
  addi t0, t1, 16
  vse32.v v22, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v22, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v23, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v23, 4
  vse32.v v0, (t0)
  addi t0, t1, 32
  vse32.v v24, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v24, 4
  vse32.v v0, (t0)
  add t0, t0, a4
  vse32.v v25, (t0)
  add t0, t0, a4
  vslidedown.vi v0, v25, 4
  vse32.v v0, (t0)
  ret
.size ime_i8_12x12, .-ime_i8_12x12
