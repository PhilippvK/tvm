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
import argparse
import json
from pathlib import Path
import uuid
import numpy as np
import tvm
from tvm import rpc
from tvm.script import tir as T
from policy import annotate, build, LowerCPUExecutionPolicy
from benchmark_dense import target

@T.prim_func
def probe(C:T.Buffer((32,),"int32")):
    for i in T.parallel(32):
        C[i]=T.call_extern("int32","sched_getcpu")

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=9090)
    p.add_argument('--extension',type=Path,default=Path('policy.so'))
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--output', type=Path, default=Path('artifacts/pr18243/cpu-policy'))
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    modules={}
    for name in ('rvv8','ime4'):
        f=annotate(probe.with_attr('global_symbol','main'),name)
        mod=tvm.IRModule({'main':f})
        try:
            tvm.build(mod,target=target(8))
        except Exception as exc:
            assert 'requires the policy initialization lowering pass' in str(exc)
        else:
            raise AssertionError('Unprepared policy compiled without initialization')
        lowered=LowerCPUExecutionPolicy(mod)
        tvm.ir.assert_structural_equal(lowered,LowerCPUExecutionPolicy(lowered))
        rt=build(mod,target(8));(out/(name+'.ll')).write_text(rt.get_source('ll'))
        rt.export_library(str(out/(name+'.tar')));modules[name]=out/(name+'.tar')
    if args.prepare_only:
        return
    session=rpc.connect('127.0.0.1',args.port,session_timeout=600)
    name='policy_'+uuid.uuid4().hex+'.so';session.upload(bytearray(args.extension.read_bytes()),name)
    extension_module = session.load_module(name)
    ext = {name: session.get_function(name) for name in
           ("poc_reset", "poc_raw_cpus", "poc_test_affinity")}
    ext['poc_reset'](False)
    remotes={}
    for policy,path in modules.items():
        name=policy+uuid.uuid4().hex+'.tar';session.upload(bytearray(path.read_bytes()),name)
        remotes[policy]=session.load_module(name)
    rows=[]
    for _ in range(10):
        for policy in ('ime4','rvv8'):
            tensor=tvm.nd.array(np.full(32,-1,dtype='int32'),device=session.cpu())
            remotes[policy]['main'](tensor)
            cpus=sorted(set(tensor.numpy().tolist()));expected=list(range(4 if policy=='ime4' else 8))
            assert cpus==expected,(policy,cpus)
            assert session.get_function('runtime.NumThreads')()==8
            rows.append({'policy':policy,'cpus':cpus,'pool_threads':8})
    tensor=tvm.nd.array(np.full(32,-77,dtype='int32'),device=session.cpu())
    print('native before',str(ext['poc_raw_cpus']()),flush=True)
    ext['poc_test_affinity'](6)
    print('native after',str(ext['poc_raw_cpus']()),flush=True)
    try:
        remotes['ime4']['main'](tensor)
    except Exception as exc:
        assert 'CPU execution policy affinity violation' in str(exc)
        np.testing.assert_array_equal(tensor.numpy(),np.full(32,-77,dtype='int32'))
        rows.append({'test':'misplaced worker rejected before body','passed':True})
    else:
        raise AssertionError('Misplaced IME worker was not rejected; generated CPUs='+str(tensor.numpy().tolist()))
    finally:
        ext['poc_test_affinity'](1)
    remotes['rvv8']['main'](tensor)
    assert sorted(set(tensor.numpy().tolist()))==list(range(8))
    rows.append({'test':'RVV8 succeeds after failure and affinity repair','passed':True})
    (out/'generated-kernel-checks.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('PASS: 20 alternating generated kernels, exact CPU sets, pool remains eight')

if __name__=='__main__':main()
