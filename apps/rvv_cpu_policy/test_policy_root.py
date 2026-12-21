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
import tvm
from tvm import te,tir,relax
from policy import annotate,LowerCPUExecutionPolicy,build


def test_policy_preserves_scheduled_root():
    a=te.placeholder((32,),'int32',name='A')
    b=te.compute((32,),lambda i:a[i]+1,name='B')
    sch=tir.Schedule(te.create_prim_func([a,b]))
    loop=sch.get_loops(sch.get_block('B'))[0]
    sch.parallel(loop)
    mod=tvm.IRModule({'main':annotate(sch.mod['main'],'rvv8')})
    lowered=LowerCPUExecutionPolicy(mod)
    assert isinstance(lowered['main'].body,tir.BlockRealize)
    # Relax's reshape detector requires a block-realize root. A top-level
    # initialization SeqStmt previously made ordinary Relax compilation fail.
    assert not relax.analysis.has_reshape_pattern(lowered['main'])
    tvm.ir.assert_structural_equal(lowered,LowerCPUExecutionPolicy(lowered))
    rt=build(mod,tvm.target.Target("llvm -mtriple=x86_64-linux-gnu"))
    ir=rt.get_source('ll')
    assert 'poc.policy.initialize' in ir
    assert ', i32 8)' in ir
