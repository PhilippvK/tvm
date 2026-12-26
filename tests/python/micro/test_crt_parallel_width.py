# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Per-launch worker counts in the restricted CRT C path."""

import re
import subprocess
from pathlib import Path
import pytest

import tvm
import tvm.testing
from tvm import tir


def source(workers, *, preserve=True, n=5, strict=False):
    x = tir.decl_buffer((n,), "int32", name="x")
    y = tir.decl_buffer((n,), "int32", name="y")
    index = tir.Var("i", "int32")
    annotations = {} if workers is None else {"tir.parallel_num_tasks": workers}
    loop = tir.For(
        index,
        0,
        n,
        tir.ForKind.PARALLEL,
        tir.BufferStore(y, x[index] + 1, [index]),
        annotations=annotations,
    )
    func = tir.PrimFunc([x, y], loop).with_attr("global_symbol", "check_width")
    config = {"tir.aot_preserve_parallel_for": preserve}
    if strict:
        config["tir.aot_require_parallel_num_tasks"] = True
    with tvm.transform.PassContext(config=config):
        return tvm.build(func, target="c").get_source()


@pytest.mark.parametrize("workers", [None, 1, 2, 4])
def test_requested_width(workers):
    c = source(workers)
    assert re.search(
        r"TVMBackendParallelLaunch\([^\n]+, " + str(workers or 0) + r"\) != 0\) return -1;", c
    )
    if workers:
        # Even an adapter that implicitly limits the team must fail before
        # any output is written on an incompatible deployment.
        assert f"penv->num_task != {workers}" in c
        assert c.index(f"penv->num_task != {workers}") < c.index("closure =")
    else:
        assert "penv->num_task !=" not in c


@pytest.mark.parametrize("workers", [-1, 0, 6, "all"])
def test_invalid_width(workers):
    with pytest.raises(tvm.error.TVMError, match="tir.parallel_num_tasks"):
        source(workers)


def test_serial_by_default():
    assert "TVMBackendParallelLaunch" not in source(None, preserve=False)


def test_strict_pool_rejects_unplanned_launch():
    assert "penv->num_task != 2" in source(2, strict=True)
    with pytest.raises(tvm.error.TVMError, match="tir.parallel_num_tasks"):
        source(None, strict=True)


@tvm.testing.requires_micro
def test_exact_coverage_and_no_writes_on_width_mismatch(tmp_path):
    """Five items on four tasks exposes idle tasks under ceil-only partitioning."""
    path = tmp_path / "check"
    driver = r"""
#include <assert.h>

static int32_t x[5] = { 10, 20, 30, 40, 50 };
static int32_t y[5];

int TVMBackendParallelLaunch(FTVMParallelLambda f, void* data, int requested) {
  assert(requested == 4);
  TVMParallelGroupEnv env = {.num_task = 2};
  assert(f(0, &env, data) != 0);
  env.num_task = 4;
  assert(f(-1, &env, data) != 0 && f(4, &env, data) != 0);
  for (int j = 0; j < 5; j++) assert(y[j] == 0);
  int seen[5] = {0};
  for (int task = 3; task >= 0; task--) {
    int writes = 0;
    assert(f(task, &env, data) == 0);
    for (int j = 0; j < 5; j++) {
      if (y[j]) {
        assert(y[j] == x[j] + 1);
        assert(++seen[j] == 1);
        ++writes;
        y[j] = 0;
      }
    }
    assert(writes == (task == 0 ? 2 : 1));
  }
  for (int j = 0; j < 5; j++) assert(seen[j] == 1);
  return 0;
}

int main(void) {
  int64_t shape[] = {5};
  DLTensor left = {x, {kDLCPU, 0}, 1, {kDLInt, 32, 1}, shape, 0, 0};
  DLTensor right = {y, {kDLCPU, 0}, 1, {kDLInt, 32, 1}, shape, 0, 0};
  TVMValue args[] = {{.v_handle=&left},{.v_handle=&right}};
  int types[] = {kTVMDLTensorHandle,kTVMDLTensorHandle};
  return __tvm_main__(args,types,2,NULL,NULL,NULL);
}
"""
    crt = Path(tvm.micro.get_standalone_crt_dir())
    subprocess.run(
        ["cc", "-O2", "-std=c11", "-I", crt / "include", "-x", "c", "-", "-o", path],
        input=source(4, strict=True) + driver,
        text=True,
        check=True,
    )
    subprocess.run([path], check=True)
