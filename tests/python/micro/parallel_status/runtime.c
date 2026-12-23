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

// Check API results directly, including failure followed by a successful call.
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <tvm/runtime/c_backend_api.h>
#include <tvm/runtime/crt/aot_executor.h>
#include <tvm/runtime/crt/packed_func.h>
#include <tvm/runtime/crt/platform.h>
#include <tvm/runtime/metadata_types.h>

void TVMLogf(const char* fmt, ...) {}
void TVMPlatformAbort(tvm_crt_error_t code) { exit(86); }

static int status;
static int calls;
static int callback(int task, TVMParallelGroupEnv* env, void* data) {
  assert(task == 0 && env->num_task == 1 && env->sync_handle == NULL && data == &status);
  assert(TVMBackendParallelBarrier(task, env) == 0);
  ++calls;
  return status;
}

static int model(TVMPackedFunc* func) {
  ++calls;
  return status;
}

int TVMPackedFunc_InitModuleFunc(TVMPackedFunc* pf, TVMModuleHandle module, const char* name,
                                 const TVMArgs* args) {
  assert(!strcmp(name, "test_run"));
  pf->Call = model;
  return 0;
}

int main(int argc, char** argv) {
  assert(argc == 2);
  struct TVMMetadata metadata = {.mod_name = "test"};
  TVMAotExecutor executor = {.metadata = &metadata};
  for (status = -1; status <= 0; ++status) {
    calls = 0;
    int rc = !strcmp(argv[1], "serial") ? TVMBackendParallelLaunch(callback, &status, 0)
                                        : TVMAotExecutor_Run(&executor);
    if (rc != status || calls != 1) return 1;
  }
  return 0;
}
