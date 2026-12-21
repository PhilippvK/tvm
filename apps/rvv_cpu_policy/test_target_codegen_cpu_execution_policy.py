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
import pytest
import tvm
from tvm.script import tir as T


@T.prim_func
def parallel_copy(A: T.Buffer((32,), "int32"), B: T.Buffer((32,), "int32")):
    for i in T.parallel(32):
        B[i] = A[i]


@pytest.mark.parametrize("threads", [4, 8])
def test_explicit_worker_count(threads):
    # Initialization is supplied by the experimental Linux runtime extension.
    func = parallel_copy.with_attr("tir.cpu_policy_threads", threads).with_attr(
        "tir.cpu_policy_prepared", 1
    )
    mod = tvm.build(func, target="llvm -mtriple=x86_64-linux-gnu")
    ir = mod.get_source("ll")
    assert f", i32 {threads})" in ir
    assert "sched_getcpu" in ir
    assert "CPU execution policy affinity violation" in ir


@pytest.mark.parametrize("threads", [4, 8])
def test_requires_initialization_lowering(threads):
    func = parallel_copy.with_attr("tir.cpu_policy_threads", threads)
    with pytest.raises(Exception, match="requires the policy initialization lowering pass"):
        tvm.build(func, target="llvm -mtriple=x86_64-linux-gnu")


def test_unannotated_kernel_unchanged():
    mod = tvm.build(parallel_copy, target="llvm -mtriple=x86_64-linux-gnu")
    ir = mod.get_source("ll")
    assert ", i32 0)" in ir
    assert "sched_getcpu" not in ir


def test_rejects_non_linux_policy():
    func = parallel_copy.with_attr("tir.cpu_policy_threads", 4).with_attr(
        "tir.cpu_policy_prepared", 1
    )
    with pytest.raises(Exception, match="requires Linux"):
        tvm.build(func, target="llvm -mtriple=x86_64-apple-darwin")


def test_rejects_parallel_barrier():
    from tvm import tir

    func = parallel_copy.with_attr("tir.cpu_policy_threads", 4).with_attr(
        "tir.cpu_policy_prepared", 1
    )
    body = tir.AttrStmt(0, "pragma_parallel_launch_point", 0,
                        tir.AttrStmt(0, "pragma_parallel_barrier_when_finish", 0, func.body))
    with pytest.raises(Exception, match="does not support parallel barriers"):
        tvm.build(func.with_body(body), target="llvm -mtriple=x86_64-linux-gnu")
