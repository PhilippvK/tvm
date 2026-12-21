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
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

// No rounding-CSR changes: widening multiply + add-half + arithmetic shift
// exactly matches the scalar TFLite high-multiply rounding for nonnegative Q31
// multipliers. The second rounding uses explicit remainder/threshold logic.
void rvv_requantize_tile(const int32_t *acc,const int32_t *bias,
                        const int32_t *mult,const int32_t *shift,int8_t *out,
                        size_t rows,size_t cols,size_t astride,size_t ostride,
                        int zero,int low,int high){
  for(size_t col=0;col<cols;){
    size_t vl=__riscv_vsetvl_e32m2(cols-col);
    vint32m2_t bv=__riscv_vle32_v_i32m2(bias+col,vl);
    vint32m2_t mv=__riscv_vle32_v_i32m2(mult+col,vl);
    vint32m2_t sh=__riscv_vle32_v_i32m2(shift+col,vl);
    vuint32m2_t left=__riscv_vreinterpret_v_i32m2_u32m2(__riscv_vmax_vx_i32m2(sh,0,vl));
    vint32m2_t negsh=__riscv_vrsub_vx_i32m2(sh,0,vl);
    vuint32m2_t right=__riscv_vreinterpret_v_i32m2_u32m2(__riscv_vmax_vx_i32m2(negsh,0,vl));
    vuint32m2_t one=__riscv_vmv_v_x_u32m2(1,vl);
    vuint32m2_t mask=__riscv_vsub_vx_u32m2(__riscv_vsll_vv_u32m2(one,right,vl),1,vl);
    vuint32m2_t base=__riscv_vsrl_vx_u32m2(mask,1,vl);
    vint32m2_t zeros=__riscv_vmv_v_x_i32m2(0,vl);
    for(size_t row=0;row<rows;row++){
      vint32m2_t x=__riscv_vadd_vv_i32m2(__riscv_vle32_v_i32m2(acc+row*astride+col,vl),bv,vl);
      x=__riscv_vsll_vv_i32m2(x,left,vl);
      vint64m4_t product=__riscv_vwmul_vv_i64m4(x,mv,vl);
      product=__riscv_vadd_vx_i64m4(product,((int64_t)1)<<30,vl);
      vint32m2_t hi=__riscv_vnsra_wx_i32m2(product,31,vl);
      vbool16_t negative=__riscv_vmslt_vx_i32m2_b16(hi,0,vl);
      vint32m2_t sign=__riscv_vmerge_vxm_i32m2(zeros,1,negative,vl);
      vuint32m2_t threshold=__riscv_vadd_vv_u32m2(base,__riscv_vreinterpret_v_i32m2_u32m2(sign),vl);
      vuint32m2_t remainder=__riscv_vand_vv_u32m2(__riscv_vreinterpret_v_i32m2_u32m2(hi),mask,vl);
      vbool16_t increment=__riscv_vmsltu_vv_u32m2_b16(threshold,remainder,vl);
      vint32m2_t carry=__riscv_vmerge_vxm_i32m2(zeros,1,increment,vl);
      vint32m2_t rounded=__riscv_vadd_vv_i32m2(__riscv_vsra_vv_i32m2(hi,right,vl),carry,vl);
      // Clamp before adding the output zero point to avoid int32 overflow at
      // extreme high-multiply values. INT8 quantization bounds make this exact.
      rounded=__riscv_vmax_vx_i32m2(rounded,low-zero,vl);
      rounded=__riscv_vmin_vx_i32m2(rounded,high-zero,vl);
      rounded=__riscv_vadd_vx_i32m2(rounded,zero,vl);
      vint16m1_t narrow16=__riscv_vnsra_wx_i16m1(rounded,0,vl);
      vint8mf2_t narrow8=__riscv_vnsra_wx_i8mf2(narrow16,0,vl);
      __riscv_vse8_v_i8mf2(out+row*ostride+col,narrow8,vl);
    }
    col+=vl;
  }
}
