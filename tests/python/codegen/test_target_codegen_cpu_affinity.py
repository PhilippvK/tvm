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
"""Ordered CPU groups on TVM's native Linux thread pool."""
import os
import subprocess
import sys

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm.script import tir as T


@T.prim_func
def probe(out: T.Buffer((64,), "int32")):
    for i in T.parallel(64):
        out[i] = T.call_extern("int32", "sched_getcpu")


@pytest.mark.parametrize("ids", [[], [-1], [1, 1], [True], [2**31]])
def test_invalid_group(ids):
    with pytest.raises(ValueError):
        probe.with_cpu_affinity(ids)


def test_schedule_and_lower():
    schedule = tvm.tir.Schedule(probe.with_cpu_affinity([3, 1]))
    lower = tvm.tir.transform.LowerCPUExecutionPolicy()
    mod = lower(schedule.mod)
    tvm.ir.assert_structural_equal(mod, lower(mod))
    assert mod.script().count("runtime.BindCPUGroup") == 1
    assert "runtime.BindCPUGroup" not in lower(tvm.IRModule.from_expr(probe)).script()


@tvm.testing.requires_llvm
@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux CPU affinity")
def test_cpu_groups():
    if tvm.support.libinfo()["USE_OPENMP"] not in ("OFF", "NOT-FOUND", "none"):
        pytest.skip("Requires the native TVM pool")
    if len(os.sched_getaffinity(0)) < 8:
        pytest.skip("Requires eight available CPUs")
    # The thread pool reads its configuration on first use and pins the caller.
    env = dict(os.environ, TVM_NUM_THREADS="8", TVM_EXCLUDE_WORKER0="1", TVM_BIND_THREADS="1")
    subprocess.run([sys.executable, __file__, "--probe"], env=env, check=True, timeout=120)


def _check_groups():
    ids = sorted(os.sched_getaffinity(0))[:8]
    pool_size = tvm.runtime.num_threads()
    before = os.sched_getaffinity(0)
    groups = [ids[:4], ids, [ids[3], ids[1], ids[4]], ids[5:6]]
    kernels = [tvm.build(tvm.tir.Schedule(probe.with_cpu_affinity(g)).mod, target="llvm") for g in groups]
    out = tvm.nd.empty((64,), dtype="int32")
    try:
        for _ in range(2):
            for group, kernel in zip(groups, kernels):
                kernel(out)
                np.testing.assert_array_equal(np.unique(out.numpy()), sorted(group))
                assert os.sched_getaffinity(0) == {group[0]}
        if not os.path.exists("/sys/devices/system/cpu/cpu1023"):
            bad = tvm.build(probe.with_cpu_affinity([ids[0], 1023]), target="llvm")
            with pytest.raises(tvm.error.TVMError, match="Cannot set CPU affinity"):
                bad(out)
            assert os.sched_getaffinity(0) == {ids[5]}
    finally:
        tvm.runtime.reset_cpu_affinity()
    assert os.sched_getaffinity(0) == before
    assert tvm.runtime.num_threads() == pool_size


if __name__ == "__main__":
    if "--probe" in sys.argv:
        _check_groups()
    else:
        tvm.testing.main()
