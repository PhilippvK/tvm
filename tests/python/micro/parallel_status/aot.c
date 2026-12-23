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

// A two-stage AOT graph. Invoke callbacks synchronously in reverse logical order.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <tvm/runtime/c_backend_api.h>
#include <tvm/runtime/c_runtime_api.h>

#ifdef DIRECT
#include <tvmgen_default.h>
#else
#ifdef LLVM_PACKED
#define tvmgen_default_run tvmgen_default___tvm_main__
void TVMAPISetLastError(const char* msg) { fprintf(stderr, "%s\n", msg); }
void* TVMBackendAllocWorkspace(int device, int id, uint64_t size, int code, int bits) {
  _Alignas(64) static float workspace[13 * 32];
  assert(size <= sizeof(workspace));
  return workspace;
}
int TVMBackendFreeWorkspace(int device, int id, void* workspace) { return 0; }
#endif
int32_t tvmgen_default_run(TVMValue*, int*, int, TVMValue*, int*, void*);
#endif

static int launches;
static int reject;
static int partial;
int TVMBackendParallelLaunch(FTVMParallelLambda f, void* data, int requested) {
  TVMParallelGroupEnv env = {.num_task = 2};
  ++launches;
  if (reject && launches >= reject) {
    if (launches == reject && partial) {
      int status = f(1, &env, data);
      assert(status == 0);
    }
    return -1;
  }
  int status = f(1, &env, data);
  return status ? status : f(0, &env, data);
}

static int run(float* x, float* y) {
#ifdef DIRECT
  struct tvmgen_default_inputs inputs = {.x = x};
  struct tvmgen_default_outputs outputs = {.output = y};
  return tvmgen_default_run(&inputs, &outputs);
#else
  int64_t shape[] = {13, 16};
  DLTensor input = {x, {kDLCPU, 0}, 2, {kDLFloat, 32, 1}, shape, 0, 0};
  DLTensor output = {y, {kDLCPU, 0}, 2, {kDLFloat, 32, 1}, shape, 0, 0};
  TVMValue args[] = {{.v_handle = &input}, {.v_handle = &output}};
  int types[] = {kTVMDLTensorHandle, kTVMDLTensorHandle};
  TVMValue result;
  int result_type;
  return tvmgen_default_run(args, types, 2, &result, &result_type, NULL);
#endif
}

static void check(int fail_at, int write_first) {
  _Alignas(64) float x[13 * 16], y[13 * 16];
  for (int i = 0; i < 13 * 16; i++) {
    x[i] = 1;
    y[i] = -7;
  }
  reject = fail_at;
  partial = write_first;
  launches = 0;
  int rc = run(x, y);
  if (rc != (fail_at ? -1 : 0) || launches != (fail_at ? fail_at : 2)) {
    fprintf(stderr, "failure at %d, partial %d, status %d, launches %d\n", fail_at, write_first, rc,
            launches);
    exit(1);
  }
  for (int i = 0; i < 13 * 16; i++) assert(y[i] == (fail_at ? -7 : 512));
}

int main(void) {
  check(0, 0);
  check(1, 0);
  check(1, 1);
  check(2, 0);
  check(0, 0);
  return 0;
}
