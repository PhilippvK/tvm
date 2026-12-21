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
#include <stdio.h>
#include <stdlib.h>
int32_t tvm_ime_slide_width3_i8(const int8_t*,const int8_t*,int32_t*,int64_t);
static uint32_t state=42;
static uint32_t rnd(void){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
int main(void){
 int strides[]={8,16,32,64,128};
 for(int si=0;si<5;si++)for(int s=0;s<1000;s++){
  int stride=strides[si];
  int8_t storage[6*128+64] __attribute__((aligned(64))),b[96];
  int8_t*a=storage+8;
  int32_t c[16],ref[16];
  for(int x=0;x<6*stride;x++)a[x]=(int8_t)rnd();
  for(int x=0;x<96;x++)b[x]=(int8_t)rnd();
  for(int x=0;x<16;x++)ref[x]=c[x]=(int)(rnd()%200001)-100000;
  for(int m=0;m<4;m++)for(int n=0;n<4;n++)for(int rx=0;rx<3;rx++)for(int k=0;k<8;k++)ref[m*4+n]+=a[(m+rx)*stride+k]*b[(rx*4+n)*8+k];
  tvm_ime_slide_width3_i8(a,b,c,stride);
  for(int x=0;x<16;x++)if(c[x]!=ref[x]){fprintf(stderr,"FAIL stride%d sample%d index%d\n",stride,s,x);return 1;}
 }
 puts("{\"helper_correct\":true,\"samples\":5000,\"strides\":[8,16,32,64,128],\"nonzero_input_offset\":8}");
 return 0;
}
