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
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <tvm/runtime/registry.h>
#include <tvm/runtime/container/array.h>
#include <tvm/runtime/container/string.h>
#include <tvm/runtime/c_backend_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sched.h>
#include <sstream>
#include <vector>
extern "C" {
#include "poc.h"
void rvv_u8_4x16_packed32(const void*,const int16_t*,int32_t*,size_t,size_t,size_t);
void rvv_u8_8x16_packed32(const void*,const int16_t*,int32_t*,size_t,size_t,size_t);
void ime_u8_4x16_packed8(const void*,const int8_t*,int32_t*,size_t,size_t);
void rvv_requantize_tile(const int32_t*,const int32_t*,const int32_t*,const int32_t*,int8_t*,size_t,size_t,size_t,size_t,int,int,int);
}
namespace rt = tvm::runtime;
namespace {
using Clock=std::chrono::steady_clock;
double Seconds(){return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();}
std::mutex mutex;
thread_local bool initialized=false;
thread_local int active=0;
bool tracing=true;
struct Event {bool ime;size_t m,n,k;int threads;std::array<int,8> cpus;std::array<size_t,8> tiles;double select,pack,kernel,restore;};
std::vector<Event> events;
uint64_t rvv_calls=0,ime_calls=0;
int NumThreads() {
  const auto* count = rt::Registry::Get("runtime.NumThreads");
  ICHECK(count);
  return (*count)();
}
void Configure(int threads){
  rt::Array<rt::String> cpus;
  for(int i=0;i<threads;i++)cpus.push_back(std::to_string(i));
  const auto* config = rt::Registry::Get("runtime.config_threadpool");
  ICHECK(config);
  (*config)(threads==8?-2:-3,threads,cpus);
  int actual=NumThreads();
  ICHECK_EQ(actual,threads)<<"Pool capacity insufficient; start RPC with TVM_NUM_THREADS=8";
  active=threads;
}
void Initialize();
void Select(int threads){Initialize();}
// TFLite's two-rounding Q31 path: division truncates toward zero.
int8_t Requantize(int64_t value,int32_t multiplier,int shift,int zero,int low,int high){
  value*=int64_t(1)<<std::max(shift,0);
  int64_t product=value*multiplier;
  int64_t nudge=product>=0?(int64_t(1)<<30):1-(int64_t(1)<<30);
  int64_t highmul=(product+nudge)/(int64_t(1)<<31);
  int right=std::max(-shift,0);
  int64_t mask=(int64_t(1)<<right)-1;
  int64_t threshold=(mask>>1)+(highmul<0);
  int64_t rounded=(highmul>>right)+((highmul&mask)>threshold);
  return static_cast<int8_t>(std::min<int64_t>(std::max<int64_t>(rounded+zero,low),high));
}
struct Work {
  bool ime=false;size_t m,n,k,mp,np,kp,mr,nr;
  const uint8_t *a;const int8_t *b;int32_t *out;
  std::vector<uint8_t> pa;
  std::vector<int8_t> b8;
  std::vector<int16_t> b16;
  std::vector<int32_t> c;
  const uint8_t *packed_a=nullptr;int32_t *kernel_c=nullptr;
  const int8_t *packed_b8=nullptr;const int16_t *packed_b16=nullptr;
  bool epilogue=false,vector_epilogue=false;
  const int32_t *bias=nullptr,*mult=nullptr,*shift=nullptr;
  int8_t *quantized_out=nullptr;int zero=0,low=-128,high=127;
  int threads=0,order=0,packed_nr=32;
  int phase=0;
  std::array<int,8> cpus;
  std::array<size_t,8> tiles{};
  std::atomic<int> error{0};
};
thread_local Work rvv_workspace,ime_workspace;
int Worker(int tid,TVMParallelGroupEnv *env,void *opaque){
  Work *w=static_cast<Work*>(opaque);
  const int expected=w->threads?w->threads:(w->ime?4:8);
  if(env->num_task!=expected||tid<0||tid>=expected){w->error.store(1);return 0;}
  // Enforce placement in the executing thread. No IME instruction precedes this gate.
  cpu_set_t actual;CPU_ZERO(&actual);
  if(sched_getaffinity(0,sizeof(actual),&actual)!=0){w->error.store(2);return 0;}
  if(w->phase==-2&&(CPU_COUNT(&actual)!=1||!CPU_ISSET(tid,&actual)||sched_getcpu()!=tid)){
    w->error.store(3);return 0;
  }
  if(CPU_COUNT(&actual)!=1||!CPU_ISSET(tid,&actual)){
    cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(tid,&mask);
    if(sched_setaffinity(0,sizeof(mask),&mask)!=0||sched_getaffinity(0,sizeof(actual),&actual)!=0){w->error.store(2);return 0;}
  }
  if(CPU_COUNT(&actual)!=1||!CPU_ISSET(tid,&actual)||sched_getcpu()!=tid){w->error.store(3);return 0;}
  w->cpus[tid]=sched_getcpu();
  auto begin=[&](size_t size){return size*tid/env->num_task;};
  auto end=[&](size_t size){return size*(tid+1)/env->num_task;};
  if(w->phase==0){
    if(w->ime){
      size_t blocks=w->mp/w->mr;
      for(size_t mb=begin(blocks);mb<end(blocks);mb++)for(size_t q=0;q<w->kp/8;q++)for(size_t r=0;r<w->mr;r++){
        uint8_t *dst=w->pa.data()+mb*w->mr*w->kp+q*w->mr*8+r*8;
        size_t m=mb*w->mr+r,k=q*8;
        if(m<w->m&&k+8<=w->k)std::memcpy(dst,w->a+m*w->k+k,8);
        else for(size_t t=0;t<8;t++)dst[t]=(m<w->m&&k+t<w->k)?w->a[m*w->k+k+t]:0;
      }
    }else{
      for(size_t m=begin(w->mp);m<end(w->mp);m++){
        if(m<w->m)std::memcpy(w->pa.data()+m*w->kp,w->a+m*w->k,w->k);
        else std::memset(w->pa.data()+m*w->kp,0,w->kp);
      }
    }
  }else if(w->phase==1){
    size_t blocks=w->np/w->nr;
    for(size_t nb=begin(blocks);nb<end(blocks);nb++){
      if(w->ime){
        int8_t *dst=w->b8.data()+nb*w->nr*w->kp;
        for(size_t q=0;q<w->kp/8;q++)for(size_t r=0;r<w->nr;r++){
          size_t n=nb*w->nr+r,k=q*8;
          int8_t *d=dst+q*w->nr*8+r*8;
          if(n<w->n&&k+8<=w->k)std::memcpy(d,w->b+n*w->k+k,8);
          else for(size_t t=0;t<8;t++)d[t]=(n<w->n&&k+t<w->k)?w->b[n*w->k+k+t]:0;
        }
      }else{
        int16_t *dst=w->b16.data()+nb*w->nr*w->kp;
        for(size_t k=0;k<w->kp;k++)for(size_t r=0;r<w->nr;r++){
          size_t n=nb*w->nr+r;dst[k*w->nr+r]=n<w->n?w->b[n*w->k+k]:0;
        }
      }
    }
  }else if(w->phase==2){
    size_t mblocks=w->mp/w->mr,nblocks=w->np/w->nr,total=mblocks*nblocks;
    const size_t first=w->order==2?size_t(tid):begin(total);
    const size_t last=w->order==2?total:end(total);
    const size_t step=w->order==2?size_t(env->num_task):1;
    w->tiles[tid]=first<last?(last-first+step-1)/step:0;
    auto rvv_kernel=w->nr==32?rvv_u8_4x32:(w->packed_nr==16?(w->mr==8?rvv_u8_8x16:rvv_u8_4x16):(w->mr==8?rvv_u8_8x16_packed32:rvv_u8_4x16_packed32));
    auto ime_kernel=w->mr==4?ime_u8_4x16_packed8:ime_u8_8x16;
    alignas(64) int32_t tile[128];
    for(size_t flat=first;flat<last;flat+=step){
      size_t nb=flat/mblocks,mb=flat%mblocks;
      if(w->order==1){mb=flat/nblocks;nb=flat%nblocks;}
      int32_t *c=w->epilogue?tile:w->kernel_c+mb*w->mr*w->np+nb*w->nr;
      size_t ldc=w->epilogue?w->nr:w->np;
      if(w->ime){
        const uint8_t *a=w->mr==4?w->packed_a+(mb/2)*8*w->kp+(mb%2)*32:w->packed_a+mb*w->mr*w->kp;
        ime_kernel(a,w->packed_b8+nb*w->nr*w->kp,c,w->kp/8,ldc);
      }else{
        const int16_t *b=w->packed_b16+((nb*w->nr)/w->packed_nr)*w->packed_nr*w->kp+(nb*w->nr)%w->packed_nr;
        rvv_kernel(w->packed_a+mb*w->mr*w->kp,b,c,w->kp,w->kp,ldc);
      }
      if(w->epilogue){
        const size_t mr=w->mr,nr=w->nr,stride=w->n;
        const int32_t * __restrict bias=w->bias+nb*nr;
        const int32_t * __restrict mult=w->mult+nb*nr;
        const int32_t * __restrict shift=w->shift+nb*nr;
        int8_t * __restrict output=w->quantized_out+mb*mr*stride+nb*nr;
        const int zero=w->zero,low=w->low,high=w->high;
        if(w->vector_epilogue){
          rvv_requantize_tile(tile,bias,mult,shift,output,mr,nr,nr,stride,zero,low,high);
        }else for(size_t r=0;r<mr;r++)for(size_t col=0;col<nr;col++){
          output[r*stride+col]=Requantize(int64_t(tile[r*nr+col])+bias[col],
              mult[col],shift[col],zero,low,high);
        }
      }
    }
  }else if(w->phase==3){
    for(size_t m=begin(w->m);m<end(w->m);m++)std::memcpy(w->out+m*w->n,w->c.data()+m*w->np,w->n*sizeof(int32_t));
  }
  return 0;
}
void Launch(Work &w,int phase){
  w.phase=phase;w.error.store(0);w.cpus.fill(-1);
  ICHECK_EQ(TVMBackendParallelLaunch(Worker,&w,w.threads?w.threads:(w.ime?4:8)),0)<<"TVM parallel launch failed";
  ICHECK_EQ(w.error.load(),0)<<"Worker count/CPU affinity gate failed before native computation";
}
// Keep eight workers pinned; a four-task launch uses their first four workers.
void Initialize(){
  if(!initialized){
    size_t vlenb;
    asm volatile("csrr %0, vlenb":"=r"(vlenb));
    ICHECK_EQ(vlenb, 32);
    Configure(8);Work probe;probe.ime=false;Launch(probe,-1);initialized=true;}
}
size_t Round(size_t x,size_t block){return (x+block-1)/block*block;}
void Check(DLTensor *t,int code,int bits){
  ICHECK(t&&t->ndim==2&&t->device.device_type==kDLCPU);
  ICHECK(t->dtype.code==code&&t->dtype.bits==bits&&t->dtype.lanes==1);
  ICHECK(!t->strides||(t->strides[1]==1&&t->strides[0]==t->shape[1]));
}
void Gemm(DLTensor *a,DLTensor *b,DLTensor *c,bool ime,bool offline=false){
  std::lock_guard<std::mutex> lock(mutex);
  Check(a,kDLUInt,8);Check(b,kDLInt,offline&&!ime?16:8);Check(c,kDLInt,32);
  size_t m=a->shape[0],k=a->shape[1],n=c->shape[1];
  ICHECK(m&&n&&k&&k<=32768&&(offline||b->shape[1]==(int64_t)k)&&c->shape[0]==(int64_t)m&&c->shape[1]==(int64_t)n);
  size_t vlenb;asm volatile("csrr %0, vlenb":"=r"(vlenb));ICHECK_EQ(vlenb,32);
  Work &w=ime?ime_workspace:rvv_workspace;w.ime=ime;w.m=m;w.n=n;w.k=k;w.mr=ime?8:4;w.nr=ime?16:32;
  w.mp=Round(m,w.mr);w.np=Round(n,w.nr);w.kp=ime?Round(k,8):k;
  w.a=static_cast<uint8_t*>(a->data)+a->byte_offset;w.b=static_cast<int8_t*>(b->data)+b->byte_offset;
  w.out=reinterpret_cast<int32_t*>(static_cast<uint8_t*>(c->data)+c->byte_offset);
  w.pa.resize(w.mp*w.kp);w.c.resize(w.mp*w.np);
  w.packed_a=w.pa.data();w.kernel_c=w.c.data();
  if(offline){
    ICHECK_EQ(b->shape[0],(int64_t)(w.np/w.nr));
    ICHECK_EQ(b->shape[1],(int64_t)(w.kp*w.nr));
    w.packed_b8=reinterpret_cast<const int8_t*>(w.b);
    w.packed_b16=reinterpret_cast<const int16_t*>(w.b);
  }else{
    ICHECK_EQ(b->shape[0],(int64_t)n);
    if(ime)w.b8.resize(w.np*w.kp);else w.b16.resize(w.np*w.kp);
    w.packed_b8=w.b8.data();w.packed_b16=w.b16.data();
  }
  double start=Seconds();Select(ime?4:8);double selected=Seconds();
  try{
    Launch(w,0);if(!offline)Launch(w,1);double packed=Seconds();Launch(w,2);auto cpus=w.cpus;Launch(w,3);double done=Seconds();
    Select(8);double restored=Seconds();
    if(ime)ime_calls++;else rvv_calls++;
    if(tracing&&events.size()<4096)events.push_back(Event{ime,m,n,k,ime?4:8,cpus,w.tiles,selected-start,packed-selected,done-packed,restored-done});
  }catch(...){Select(8);throw;}
}
// Selected ResNet operator 9: prepacked A/B, direct C, no packing or copy.
const int32_t *Vector32(DLTensor *t,int size){
  ICHECK(t&&t->ndim==1&&t->device.device_type==kDLCPU&&t->shape[0]==size);
  ICHECK(t->dtype.code==kDLInt&&t->dtype.bits==32&&t->dtype.lanes==1);
  ICHECK(!t->strides||t->strides[0]==1);
  return reinterpret_cast<const int32_t*>(static_cast<uint8_t*>(t->data)+t->byte_offset);
}
void Layer9Raw(DLTensor *a,DLTensor *b,DLTensor *c,bool ime,
               DLTensor *bias=nullptr,DLTensor *mult=nullptr,DLTensor *shift=nullptr,DLTensor *quant=nullptr,bool vector_epilogue=false,DLTensor *config=nullptr){
  std::lock_guard<std::mutex> lock(mutex);Initialize();
  Check(a,kDLUInt,8);Check(b,kDLInt,ime?8:16);Check(c,kDLInt,bias?8:32);
  ICHECK_EQ(a->shape[0],ime?8:64);ICHECK_EQ(a->shape[1],ime?4608:576);

  ICHECK_EQ(c->shape[0],64);ICHECK_EQ(c->shape[1],64);
  Work w;w.ime=ime;w.m=w.mp=64;w.n=w.np=64;w.k=w.kp=576;w.mr=ime?8:4;w.nr=ime?16:32;
  if(config){
    const int32_t *cfg=Vector32(config,config->shape[0]==5?5:4);
    if(config->shape[0]==5) w.packed_nr=cfg[4];
    w.mr=cfg[0];w.nr=cfg[1];w.threads=cfg[2];w.order=cfg[3];
    ICHECK(ime?((w.mr==4||w.mr==8)&&w.nr==16):((w.mr==4&&(w.nr==16||w.nr==32))||(w.mr==8&&w.nr==16)));
    ICHECK(w.threads==1||w.threads==2||w.threads==4||(!ime&&w.threads==8));
    ICHECK(w.order>=0&&w.order<=2);
    ICHECK(w.packed_nr==32||(!ime&&w.packed_nr==16&&w.nr==16));
  }
  ICHECK_EQ(b->shape[0],ime?4:64/w.packed_nr);
  ICHECK_EQ(b->shape[1],ime?9216:w.packed_nr*576);
  w.packed_a=static_cast<uint8_t*>(a->data)+a->byte_offset;
  w.packed_b8=static_cast<int8_t*>(b->data)+b->byte_offset;
  w.packed_b16=reinterpret_cast<const int16_t*>(static_cast<uint8_t*>(b->data)+b->byte_offset);
  w.kernel_c=reinterpret_cast<int32_t*>(static_cast<uint8_t*>(c->data)+c->byte_offset);
  if(bias){
    w.epilogue=true;w.vector_epilogue=vector_epilogue;w.bias=Vector32(bias,64);w.mult=Vector32(mult,64);w.shift=Vector32(shift,64);
    const int32_t *q=Vector32(quant,3);w.zero=q[0];w.low=q[1];w.high=q[2];
    ICHECK(w.zero>=-128&&w.zero<=127&&w.low>=-128&&w.high<=127&&w.low<=w.high);
    for(int col=0;col<64;col++)ICHECK(w.shift[col]>=-31&&w.shift[col]<=30&&w.mult[col]>=0);
    w.quantized_out=reinterpret_cast<int8_t*>(static_cast<uint8_t*>(c->data)+c->byte_offset);
  }
  Launch(w,2);
  if(tracing&&events.size()<4096)events.push_back(Event{ime,64,64,576,w.threads?w.threads:(ime?4:8),w.cpus,w.tiles,0,0,0,0});
}
void Layer9RVV(DLTensor *a,DLTensor *b,DLTensor *c){Layer9Raw(a,b,c,false);}
void Layer9IME(DLTensor *a,DLTensor *b,DLTensor *c){Layer9Raw(a,b,c,true);}
void Layer9EpiRVV(DLTensor *a,DLTensor *b,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *c){Layer9Raw(a,b,c,false,bias,mult,shift,quant);}
void Layer9EpiIME(DLTensor *a,DLTensor *b,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *c){Layer9Raw(a,b,c,true,bias,mult,shift,quant);}
void Layer9VecRVV(DLTensor *a,DLTensor *b,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *c){Layer9Raw(a,b,c,false,bias,mult,shift,quant,true);}
void Layer9VecIME(DLTensor *a,DLTensor *b,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *c){Layer9Raw(a,b,c,true,bias,mult,shift,quant,true);}
void Layer9TunedRVV(DLTensor *a,DLTensor *b,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *config,DLTensor *c){Layer9Raw(a,b,c,false,bias,mult,shift,quant,true,config);}
void Layer9TunedIME(DLTensor *a,DLTensor *b,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *config,DLTensor *c){Layer9Raw(a,b,c,true,bias,mult,shift,quant,true,config);}
void Layer9TunedRawRVV(DLTensor *a,DLTensor *b,DLTensor *config,DLTensor *c){Layer9Raw(a,b,c,false,nullptr,nullptr,nullptr,nullptr,false,config);}
void Layer9TunedRawIME(DLTensor *a,DLTensor *b,DLTensor *config,DLTensor *c){Layer9Raw(a,b,c,true,nullptr,nullptr,nullptr,nullptr,false,config);}
void TestRequantVector(DLTensor *acc,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *output){
  Check(acc,kDLInt,32);Check(output,kDLInt,8);
  ICHECK(acc->shape[1]==64&&output->shape[1]==64&&output->shape[0]==acc->shape[0]);
  auto b=Vector32(bias,64),m=Vector32(mult,64),s=Vector32(shift,64),q=Vector32(quant,3);
  auto in=reinterpret_cast<const int32_t*>(static_cast<uint8_t*>(acc->data)+acc->byte_offset);
  auto out=static_cast<int8_t*>(output->data)+output->byte_offset;
  rvv_requantize_tile(in,b,m,s,out,acc->shape[0],64,64,64,q[0],q[1],q[2]);
}
void TestRequant(DLTensor *acc,DLTensor *bias,DLTensor *mult,DLTensor *shift,DLTensor *quant,DLTensor *output){
  Check(acc,kDLInt,32);Check(output,kDLInt,8);
  ICHECK(acc->shape[1]==64&&output->shape[1]==64&&output->shape[0]==acc->shape[0]);
  auto b=Vector32(bias,64),m=Vector32(mult,64),s=Vector32(shift,64),q=Vector32(quant,3);
  auto in=reinterpret_cast<const int32_t*>(static_cast<uint8_t*>(acc->data)+acc->byte_offset);
  auto out=static_cast<int8_t*>(output->data)+output->byte_offset;
  for(int64_t row=0;row<acc->shape[0];row++)for(int col=0;col<64;col++)out[row*64+col]=Requantize(int64_t(in[row*64+col])+b[col],m[col],s[col],q[0],q[1],q[2]);
}
void PolicyInitialize(int threads){
  ICHECK(threads==4||threads==8);
  Initialize();
  ICHECK_EQ(NumThreads(),8);
  // Audit placement before launching a kernel, with error state published before
  // callbacks complete. This also protects serial IME code at function entry.
  Work audit;audit.ime=false;audit.phase=-2;audit.error.store(0);
  TVMBackendParallelLaunch(Worker,&audit,8);
  ICHECK_EQ(audit.error.load(),0)<<"CPU execution policy affinity violation";
  cpu_set_t mask;CPU_ZERO(&mask);
  ICHECK_EQ(sched_getaffinity(0,sizeof(mask),&mask),0);
  ICHECK(CPU_COUNT(&mask)==1&&CPU_ISSET(0,&mask)&&sched_getcpu()==0)
      << "CPU policy caller affinity changed after initialization";
}
// Diagnostic hook: change worker one's singleton affinity without executing IME.
int SetTestAffinity(int tid,TVMParallelGroupEnv*,void *opaque){
  if(tid==1){cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(*static_cast<int*>(opaque),&mask);
    return sched_setaffinity(0,sizeof(mask),&mask);}
  return 0;
}
void TestAffinity(int cpu){
  ICHECK(cpu==1||cpu==6);Initialize();
  ICHECK_EQ(TVMBackendParallelLaunch(SetTestAffinity,&cpu,8),0);
}
int RawCPU(int tid,TVMParallelGroupEnv*,void *opaque){static_cast<int*>(opaque)[tid]=sched_getcpu();return 0;}
rt::String RawCPUs(){
  int cpus[8];Initialize();TVMBackendParallelLaunch(RawCPU,cpus,8);
  std::ostringstream s;for(int i=0;i<8;i++){if(i)s<<",";s<<cpus[i];}return s.str();
}
void RVV(DLTensor *a,DLTensor *b,DLTensor *c){Gemm(a,b,c,false);}
void IME(DLTensor *a,DLTensor *b,DLTensor *c){Gemm(a,b,c,true);}
void RVVPrepacked(DLTensor *a,DLTensor *b,DLTensor *c){Gemm(a,b,c,false,true);}
void IMEPrepacked(DLTensor *a,DLTensor *b,DLTensor *c){Gemm(a,b,c,true,true);}
rt::String Stats(){
  std::lock_guard<std::mutex> lock(mutex);std::ostringstream s;
  s<<"{\"rvv_calls\":"<<rvv_calls<<",\"ime_calls\":"<<ime_calls<<",\"events\":[";
  for(size_t i=0;i<events.size();i++){const auto&e=events[i];if(i)s<<",";
    s<<"{\"kind\":\""<<(e.ime?"ime":"rvv")<<"\",\"threads\":"<<e.threads<<",\"shape\":["<<e.m<<","<<e.n<<","<<e.k<<"],\"cpus\":[";
    for(int t=0;t<e.threads;t++){if(t)s<<",";s<<e.cpus[t];}
    s<<"],\"worker_tiles\":[";
    for(int t=0;t<e.threads;t++){if(t)s<<",";s<<e.tiles[t];}
    s<<"],\"select_seconds\":"<<e.select<<",\"pack_seconds\":"<<e.pack<<",\"kernel_and_copy_seconds\":"<<e.kernel<<",\"restore_seconds\":"<<e.restore<<"}";
  }
  s<<"],\"final_threads\":"<<NumThreads()<<"}";return s.str();
}
void Reset(bool enable_trace){std::lock_guard<std::mutex> lock(mutex);Initialize();Select(8);tracing=enable_trace;events.clear();rvv_calls=0;ime_calls=0;}
rt::String SwitchCost(int count){
  std::lock_guard<std::mutex> lock(mutex);ICHECK(count>0&&count<=10000);Initialize();Select(8);
  Work probe;double start=Seconds();for(int i=0;i<count;i++){probe.ime=true;Launch(probe,-1);probe.ime=false;Launch(probe,-1);}double elapsed=Seconds()-start;
  std::ostringstream s;s<<"{\"round_trips\":"<<count<<",\"mean_empty_4_8_launch_seconds\":"<<elapsed/count<<",\"final_threads\":"<<active<<"}";return s.str();
}
}
TVM_REGISTER_GLOBAL("poc_test_requant").set_body_typed(TestRequant);
TVM_REGISTER_GLOBAL("poc_test_requant_vector").set_body_typed(TestRequantVector);
TVM_REGISTER_GLOBAL("poc_raw_cpus").set_body_typed(RawCPUs);
TVM_REGISTER_GLOBAL("poc_test_affinity").set_body_typed(TestAffinity);
TVM_REGISTER_GLOBAL("poc_rvv").set_body_typed(RVV);
TVM_REGISTER_GLOBAL("poc_ime").set_body_typed(IME);
TVM_REGISTER_GLOBAL("poc_stats").set_body_typed(Stats);
TVM_REGISTER_GLOBAL("poc_reset").set_body_typed(Reset);
TVM_REGISTER_GLOBAL("poc_switch_cost").set_body_typed(SwitchCost);
TVM_REGISTER_GLOBAL("poc.switch.rvv").set_body_typed(RVV);
TVM_REGISTER_GLOBAL("poc.switch.ime").set_body_typed(IME);
TVM_REGISTER_GLOBAL("poc.policy.initialize").set_body_typed(PolicyInitialize);
TVM_REGISTER_GLOBAL("poc.layer9.tuned.rvv").set_body_typed(Layer9TunedRVV);
TVM_REGISTER_GLOBAL("poc.layer9.tuned.ime").set_body_typed(Layer9TunedIME);
TVM_REGISTER_GLOBAL("poc.layer9.tuned_raw.rvv").set_body_typed(Layer9TunedRawRVV);
TVM_REGISTER_GLOBAL("poc.layer9.tuned_raw.ime").set_body_typed(Layer9TunedRawIME);
TVM_REGISTER_GLOBAL("poc.layer9.vector_epilogue.rvv").set_body_typed(Layer9VecRVV);
TVM_REGISTER_GLOBAL("poc.layer9.vector_epilogue.ime").set_body_typed(Layer9VecIME);
TVM_REGISTER_GLOBAL("poc.layer9.epilogue.rvv").set_body_typed(Layer9EpiRVV);
TVM_REGISTER_GLOBAL("poc.layer9.epilogue.ime").set_body_typed(Layer9EpiIME);
TVM_REGISTER_GLOBAL("poc.layer9.raw.rvv").set_body_typed(Layer9RVV);
TVM_REGISTER_GLOBAL("poc.layer9.raw.ime").set_body_typed(Layer9IME);
TVM_REGISTER_GLOBAL("poc.prepacked.rvv").set_body_typed(RVVPrepacked);
TVM_REGISTER_GLOBAL("poc.prepacked.ime").set_body_typed(IMEPrepacked);
