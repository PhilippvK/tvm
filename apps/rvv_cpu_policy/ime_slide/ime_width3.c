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
/* Companion of tensor_intrin.py. Packed B[3][4][8], contiguous C[4][4].
 * A[6][8] has an arbitrary byte row stride, with 8-byte-aligned row starts.
 * Accumulates into an existing C tile; no input over-read. */
#include <stdint.h>
int32_t tvm_ime_slide_width3_i8(const int8_t*a,const int8_t*b,int32_t*c,int64_t stride){
 __asm__ volatile(
 "vsetvli t1,zero,e32,m2,ta,ma\n\t"
 "vle32.v v28,(%[c])\n\t"
 "vsetivli zero,4,e64,m1,ta,ma\n\t"
 "vlse64.v v0,(%[a]),%[stride]\n\t"
 "slli t0,%[stride],2\n\t"
 "add t0,t0,%[a]\n\t"
 "vsetivli zero,2,e64,m1,ta,ma\n\t"
 "vlse64.v v1,(t0),%[stride]\n\t"
 "vsetvli t1,zero,e8,m1,ta,ma\n\t"
 "vle8.v v4,(%[b])\n\t"
 "vmadot v28,v0,v4\n\t"
 "addi t0,%[b],32\n\t"
 "vle8.v v4,(t0)\n\t"
 "vmadot1 v28,v0,v4\n\t"
 "addi t0,t0,32\n\t"
 "vle8.v v4,(t0)\n\t"
 "vmadot2 v28,v0,v4\n\t"
 "vsetvli t1,zero,e32,m2,ta,ma\n\t"
 "vse32.v v28,(%[c])\n\t"
 : : [a]"r"(a),[b]"r"(b),[c]"r"(c),[stride]"r"(stride)
 : "t0","t1","v0","v1","v4","v28","v29","memory");
 return 0;
}

/* Same three-tap contract, ordinary IME control implementation. */
int32_t tvm_ime_base_width3_i8(const int8_t*a,const int8_t*b,int32_t*c,int64_t stride){
 __asm__ volatile(
 "vsetvli t1,zero,e32,m2,ta,ma\n\t"
 "vle32.v v28,(%[c])\n\t"
 "vsetivli zero,4,e64,m1,ta,ma\n\t"
 "vlse64.v v0,(%[a]),%[stride]\n\t"
 "add t0,%[a],%[stride]\n\t"
 "vlse64.v v2,(t0),%[stride]\n\t"
 "add t0,t0,%[stride]\n\t"
 "vlse64.v v4,(t0),%[stride]\n\t"
 "vsetvli t1,zero,e8,m1,ta,ma\n\t"
 "vle8.v v8,(%[b])\n\t"
 "vmadot v28,v0,v8\n\t"
 "addi t0,%[b],32\n\t"
 "vle8.v v8,(t0)\n\t"
 "vmadot v28,v2,v8\n\t"
 "addi t0,t0,32\n\t"
 "vle8.v v8,(t0)\n\t"
 "vmadot v28,v4,v8\n\t"
 "vsetvli t1,zero,e32,m2,ta,ma\n\t"
 "vse32.v v28,(%[c])\n\t"
 : : [a]"r"(a),[b]"r"(b),[c]"r"(c),[stride]"r"(stride)
 : "t0","t1","v0","v2","v4","v8","v28","v29","memory");
 return 0;
}

/* Declared eight-pixel input footprint; caller must supply readable guards. */
int32_t tvm_ime_guarded_width3_i8(const int8_t*a,const int8_t*b,int32_t*c,int64_t stride){
 __asm__ volatile(
 "vsetvli t1,zero,e32,m2,ta,ma\n\t"
 "vle32.v v28,(%[c])\n\t"
 "vsetivli zero,8,e64,m2,ta,ma\n\t"
 "vlse64.v v0,(%[a]),%[stride]\n\t"
 "vsetvli t1,zero,e8,m1,ta,ma\n\t"
 "vle8.v v4,(%[b])\n\t"
 "vmadot v28,v0,v4\n\t"
 "addi t0,%[b],32\n\t"
 "vle8.v v4,(t0)\n\t"
 "vmadot1 v28,v0,v4\n\t"
 "addi t0,t0,32\n\t"
 "vle8.v v4,(t0)\n\t"
 "vmadot2 v28,v0,v4\n\t"
 "vsetvli t1,zero,e32,m2,ta,ma\n\t"
 "vse32.v v28,(%[c])\n\t"
 : : [a]"r"(a),[b]"r"(b),[c]"r"(c),[stride]"r"(stride)
 : "t0","t1","v0","v1","v4","v28","v29","memory");
 return 0;
}
