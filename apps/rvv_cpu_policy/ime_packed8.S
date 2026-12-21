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
.global ime_u8_4x16_packed8
.type ime_u8_4x16_packed8, @function
ime_u8_4x16_packed8:
  vsetvli t0, zero, e32, m2, ta, ma
  vmv.v.i v8, 0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  vsetvli t0, zero, e8, m1, ta, ma
.Lloop_ime_u8_4x16_packed8:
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
  addi a0, a0, 64
  addi a1, a1, 128
  addi a3, a3, -1
  bnez a3, .Lloop_ime_u8_4x16_packed8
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
.size ime_u8_4x16_packed8, .-ime_u8_4x16_packed8
