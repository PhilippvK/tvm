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
#include "poc.h"
#include <riscv_vector.h>

void rvv_u8_4x16(const void *av, const int16_t *b, int32_t *c, size_t k, size_t lda, size_t ldc) {
  const uint8_t *a = av;
  size_t vl = 16;
  vint32m2_t c0 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c1 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c2 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c3 = __riscv_vmv_v_x_i32m2(0, vl);
  for (size_t p = 0; p < k; ++p) {
    vint16m1_t w = __riscv_vle16_v_i16m1(b + p * 16, vl);
    c0 = __riscv_vwmacc_vx_i32m2(c0, (int16_t)a[0 * lda + p], w, vl);
    c1 = __riscv_vwmacc_vx_i32m2(c1, (int16_t)a[1 * lda + p], w, vl);
    c2 = __riscv_vwmacc_vx_i32m2(c2, (int16_t)a[2 * lda + p], w, vl);
    c3 = __riscv_vwmacc_vx_i32m2(c3, (int16_t)a[3 * lda + p], w, vl);
  }
  __riscv_vse32_v_i32m2(c + 0 * ldc, c0, vl);
  __riscv_vse32_v_i32m2(c + 1 * ldc, c1, vl);
  __riscv_vse32_v_i32m2(c + 2 * ldc, c2, vl);
  __riscv_vse32_v_i32m2(c + 3 * ldc, c3, vl);
}

void rvv_u8_8x16(const void *av, const int16_t *b, int32_t *c, size_t k, size_t lda, size_t ldc) {
  const uint8_t *a = av;
  size_t vl = 16;
  vint32m2_t c0 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c1 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c2 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c3 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c4 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c5 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c6 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c7 = __riscv_vmv_v_x_i32m2(0, vl);
  for (size_t p = 0; p < k; ++p) {
    vint16m1_t w = __riscv_vle16_v_i16m1(b + p * 16, vl);
    c0 = __riscv_vwmacc_vx_i32m2(c0, (int16_t)a[0 * lda + p], w, vl);
    c1 = __riscv_vwmacc_vx_i32m2(c1, (int16_t)a[1 * lda + p], w, vl);
    c2 = __riscv_vwmacc_vx_i32m2(c2, (int16_t)a[2 * lda + p], w, vl);
    c3 = __riscv_vwmacc_vx_i32m2(c3, (int16_t)a[3 * lda + p], w, vl);
    c4 = __riscv_vwmacc_vx_i32m2(c4, (int16_t)a[4 * lda + p], w, vl);
    c5 = __riscv_vwmacc_vx_i32m2(c5, (int16_t)a[5 * lda + p], w, vl);
    c6 = __riscv_vwmacc_vx_i32m2(c6, (int16_t)a[6 * lda + p], w, vl);
    c7 = __riscv_vwmacc_vx_i32m2(c7, (int16_t)a[7 * lda + p], w, vl);
  }
  __riscv_vse32_v_i32m2(c + 0 * ldc, c0, vl);
  __riscv_vse32_v_i32m2(c + 1 * ldc, c1, vl);
  __riscv_vse32_v_i32m2(c + 2 * ldc, c2, vl);
  __riscv_vse32_v_i32m2(c + 3 * ldc, c3, vl);
  __riscv_vse32_v_i32m2(c + 4 * ldc, c4, vl);
  __riscv_vse32_v_i32m2(c + 5 * ldc, c5, vl);
  __riscv_vse32_v_i32m2(c + 6 * ldc, c6, vl);
  __riscv_vse32_v_i32m2(c + 7 * ldc, c7, vl);
}

void rvv_u8_4x32(const void *av, const int16_t *b, int32_t *c, size_t k, size_t lda, size_t ldc) {
  const uint8_t *a = av;
  size_t vl = 32;
  vint32m4_t c0 = __riscv_vmv_v_x_i32m4(0, vl);
  vint32m4_t c1 = __riscv_vmv_v_x_i32m4(0, vl);
  vint32m4_t c2 = __riscv_vmv_v_x_i32m4(0, vl);
  vint32m4_t c3 = __riscv_vmv_v_x_i32m4(0, vl);
  for (size_t p = 0; p < k; ++p) {
    vint16m2_t w = __riscv_vle16_v_i16m2(b + p * 32, vl);
    c0 = __riscv_vwmacc_vx_i32m4(c0, (int16_t)a[0 * lda + p], w, vl);
    c1 = __riscv_vwmacc_vx_i32m4(c1, (int16_t)a[1 * lda + p], w, vl);
    c2 = __riscv_vwmacc_vx_i32m4(c2, (int16_t)a[2 * lda + p], w, vl);
    c3 = __riscv_vwmacc_vx_i32m4(c3, (int16_t)a[3 * lda + p], w, vl);
  }
  __riscv_vse32_v_i32m4(c + 0 * ldc, c0, vl);
  __riscv_vse32_v_i32m4(c + 1 * ldc, c1, vl);
  __riscv_vse32_v_i32m4(c + 2 * ldc, c2, vl);
  __riscv_vse32_v_i32m4(c + 3 * ldc, c3, vl);
}

void rvv_i8_4x16(const void *av, const int16_t *b, int32_t *c, size_t k, size_t lda, size_t ldc) {
  const int8_t *a = av;
  size_t vl = 16;
  vint32m2_t c0 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c1 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c2 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c3 = __riscv_vmv_v_x_i32m2(0, vl);
  for (size_t p = 0; p < k; ++p) {
    vint16m1_t w = __riscv_vle16_v_i16m1(b + p * 16, vl);
    c0 = __riscv_vwmacc_vx_i32m2(c0, (int16_t)a[0 * lda + p], w, vl);
    c1 = __riscv_vwmacc_vx_i32m2(c1, (int16_t)a[1 * lda + p], w, vl);
    c2 = __riscv_vwmacc_vx_i32m2(c2, (int16_t)a[2 * lda + p], w, vl);
    c3 = __riscv_vwmacc_vx_i32m2(c3, (int16_t)a[3 * lda + p], w, vl);
  }
  __riscv_vse32_v_i32m2(c + 0 * ldc, c0, vl);
  __riscv_vse32_v_i32m2(c + 1 * ldc, c1, vl);
  __riscv_vse32_v_i32m2(c + 2 * ldc, c2, vl);
  __riscv_vse32_v_i32m2(c + 3 * ldc, c3, vl);
}

void rvv_i8_8x16(const void *av, const int16_t *b, int32_t *c, size_t k, size_t lda, size_t ldc) {
  const int8_t *a = av;
  size_t vl = 16;
  vint32m2_t c0 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c1 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c2 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c3 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c4 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c5 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c6 = __riscv_vmv_v_x_i32m2(0, vl);
  vint32m2_t c7 = __riscv_vmv_v_x_i32m2(0, vl);
  for (size_t p = 0; p < k; ++p) {
    vint16m1_t w = __riscv_vle16_v_i16m1(b + p * 16, vl);
    c0 = __riscv_vwmacc_vx_i32m2(c0, (int16_t)a[0 * lda + p], w, vl);
    c1 = __riscv_vwmacc_vx_i32m2(c1, (int16_t)a[1 * lda + p], w, vl);
    c2 = __riscv_vwmacc_vx_i32m2(c2, (int16_t)a[2 * lda + p], w, vl);
    c3 = __riscv_vwmacc_vx_i32m2(c3, (int16_t)a[3 * lda + p], w, vl);
    c4 = __riscv_vwmacc_vx_i32m2(c4, (int16_t)a[4 * lda + p], w, vl);
    c5 = __riscv_vwmacc_vx_i32m2(c5, (int16_t)a[5 * lda + p], w, vl);
    c6 = __riscv_vwmacc_vx_i32m2(c6, (int16_t)a[6 * lda + p], w, vl);
    c7 = __riscv_vwmacc_vx_i32m2(c7, (int16_t)a[7 * lda + p], w, vl);
  }
  __riscv_vse32_v_i32m2(c + 0 * ldc, c0, vl);
  __riscv_vse32_v_i32m2(c + 1 * ldc, c1, vl);
  __riscv_vse32_v_i32m2(c + 2 * ldc, c2, vl);
  __riscv_vse32_v_i32m2(c + 3 * ldc, c3, vl);
  __riscv_vse32_v_i32m2(c + 4 * ldc, c4, vl);
  __riscv_vse32_v_i32m2(c + 5 * ldc, c5, vl);
  __riscv_vse32_v_i32m2(c + 6 * ldc, c6, vl);
  __riscv_vse32_v_i32m2(c + 7 * ldc, c7, vl);
}

void rvv_i8_4x32(const void *av, const int16_t *b, int32_t *c, size_t k, size_t lda, size_t ldc) {
  const int8_t *a = av;
  size_t vl = 32;
  vint32m4_t c0 = __riscv_vmv_v_x_i32m4(0, vl);
  vint32m4_t c1 = __riscv_vmv_v_x_i32m4(0, vl);
  vint32m4_t c2 = __riscv_vmv_v_x_i32m4(0, vl);
  vint32m4_t c3 = __riscv_vmv_v_x_i32m4(0, vl);
  for (size_t p = 0; p < k; ++p) {
    vint16m2_t w = __riscv_vle16_v_i16m2(b + p * 32, vl);
    c0 = __riscv_vwmacc_vx_i32m4(c0, (int16_t)a[0 * lda + p], w, vl);
    c1 = __riscv_vwmacc_vx_i32m4(c1, (int16_t)a[1 * lda + p], w, vl);
    c2 = __riscv_vwmacc_vx_i32m4(c2, (int16_t)a[2 * lda + p], w, vl);
    c3 = __riscv_vwmacc_vx_i32m4(c3, (int16_t)a[3 * lda + p], w, vl);
  }
  __riscv_vse32_v_i32m4(c + 0 * ldc, c0, vl);
  __riscv_vse32_v_i32m4(c + 1 * ldc, c1, vl);
  __riscv_vse32_v_i32m4(c + 2 * ldc, c2, vl);
  __riscv_vse32_v_i32m4(c + 3 * ldc, c3, vl);
}
