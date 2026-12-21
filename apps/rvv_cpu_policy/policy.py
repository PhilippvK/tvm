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
from tvm import tir

POLICIES = {"rvv8": 8, "ime4": 4}

def annotate(func, policy):
    threads = POLICIES[policy]
    return func.with_attr("tir.cpu_policy", policy).with_attr("tir.cpu_policy_threads", threads)

@tir.transform.prim_func_pass(opt_level=0)
def LowerCPUExecutionPolicy(func, mod, ctx):
    policy = func.attrs.get("tir.cpu_policy") if func.attrs else None
    if policy is None:
        return func
    threads = POLICIES[str(policy)]
    if int(func.attrs["tir.cpu_policy_threads"]) != threads:
        raise ValueError("Inconsistent CPU execution policy")
    if func.attrs.get("tir.cpu_policy_prepared", 0):
        return func
    initialize = tir.Evaluate(tir.call_packed("poc.policy.initialize", threads))
    body=func.body
    if isinstance(body,tir.BlockRealize):
        block=body.block
        block=tir.Block(block.iter_vars,block.reads,block.writes,block.name_hint,
            tir.SeqStmt([initialize,block.body]),block.init,block.alloc_buffers,
            block.match_buffers,block.annotations)
        body=tir.BlockRealize(body.iter_values,body.predicate,block)
    else:
        body=tir.SeqStmt([initialize,body])
    return func.with_body(body).with_attr("tir.cpu_policy_prepared", 1)

def build(mod, target, params=None):
    return tvm.build(LowerCPUExecutionPolicy(mod), target=target)
