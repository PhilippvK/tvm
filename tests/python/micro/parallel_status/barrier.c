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

// A failed barrier must prevent all stores in the dependent phase.
#include <assert.h>
#include <stdio.h>
#include <tvm/runtime/c_backend_api.h>

int32_t barrier_op(TVMValue*, int*, int, TVMValue*, int*, void*);
void TVMAPISetLastError(const char* msg) { fprintf(stderr, "%s\n", msg); }

#ifdef FAIL_BARRIER
int TVMBackendParallelLaunch(FTVMParallelLambda f, void* data, int requested) {
  TVMParallelGroupEnv env = {.num_task = 1};
  return f(0, &env, data);
}

int TVMBackendParallelBarrier(int id, TVMParallelGroupEnv* env) { return -1; }
#endif

int main(void) {
  _Alignas(64) int32_t x[16], y[16];
  for (int i = 0; i < 16; ++i) {
    x[i] = i;
    y[i] = -7;
  }
  int64_t shape[] = {16};
  DLTensor input = {x, {kDLCPU, 0}, 1, {kDLInt, 32, 1}, shape, 0, 0};
  DLTensor output = {y, {kDLCPU, 0}, 1, {kDLInt, 32, 1}, shape, 0, 0};
  TVMValue args[] = {{.v_handle = &input}, {.v_handle = &output}};
  int types[] = {kTVMDLTensorHandle, kTVMDLTensorHandle};
  TVMValue result;
  int result_type;
  int rc = barrier_op(args, types, 2, &result, &result_type, NULL);
#ifdef FAIL_BARRIER
  if (rc != -1 || y[0] != -7) {
    fprintf(stderr, "barrier returned -1, operator returned %d, output[0] = %d\n", rc, y[0]);
    return 1;
  }
  for (int i = 0; i < 16; ++i) assert(y[i] == -7);
#else
  assert(rc == 0);
  for (int i = 0; i < 16; ++i) assert(y[i] == (i + 1) * 2);
#endif
  return 0;
}
