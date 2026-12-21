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
import gc
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import tvm
from tvm import rpc, relax
from tvm.script import tir as T

from benchmark_dense import target
from resnet8_model import build_graph, compile_model, validate_vm, fc_as_conv


def packed_gemm(shape,kind,offline=False):
    m,n,k=shape
    symbol=('poc.prepacked.' if offline else 'poc.switch.')+kind
    nr=16 if kind=='ime' else 32
    kp=(k+7)//8*8 if kind=='ime' else k
    bshape=((n+nr-1)//nr,nr*kp) if offline else (n,k)
    bdtype='int16' if offline and kind=='rvv' else 'int8'

    @T.prim_func
    def main(A:T.Buffer((m,k),'uint8'),B:T.Buffer(bshape,bdtype),C:T.Buffer((m,n),'int32')):
        T.evaluate(T.call_packed(symbol,A,B,C))

    return main.with_attr("poc.cpu_weight_layout",kind) if offline else main


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=9090)
    parser.add_argument('--references',type=Path,default=Path(__file__).parent / 'reference/resnet8-validation32')
    parser.add_argument('--extension',type=Path,default=Path('policy.so'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/pr18243/rpc-switch'))
    parser.add_argument('--offline-weights',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--generated-policy',action='store_true')
    parser.add_argument('--policies',nargs='+',choices=['rvv','ime','mixed'],default=['rvv','ime','mixed'])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    directory=args.references.resolve();model=json.loads((directory/'model.json').read_text())
    layers=[layer for layer in model['operators'] if layer['kind'] in ('CONV_2D','FULLY_CONNECTED')]
    mappings={};archives={}
    for policy in args.policies:
        scheduled={};mapping={}
        for order,layer in enumerate(layers):
            conv=fc_as_conv(layer) if layer['kind']=='FULLY_CONNECTED' else layer
            shape=(int(np.prod(conv['outputs'][0]['shape'][:3])),conv['outputs'][0]['shape'][3],int(np.prod(conv['inputs'][1]['shape'][1:])))
            kind=('rvv' if order%2==0 else 'ime') if policy=='mixed' else policy
            index=layer['operator_index_0based'];mapping[str(index)]=kind;scheduled[index]=packed_gemm(shape,kind,args.offline_weights)
            if args.generated_policy:
                from policy import annotate
                scheduled[index]=annotate(scheduled[index], 'ime4' if kind=='ime' else 'rvv8')
        folder=args.output/policy;folder.mkdir(exist_ok=True)
        graph=build_graph(model,directory,scheduled)
        if args.offline_weights:
            from weight_layout import FoldCPUWeightPacking
            (folder/'before-weight-fold.relax').write_text(graph.script())
            graph=FoldCPUWeightPacking(graph)
        if args.generated_policy:
            from policy import LowerCPUExecutionPolicy
            graph=LowerCPUExecutionPolicy(graph)
        (folder/'model.relax').write_text(graph.script())
        executable=compile_model(graph,target(8));archive=folder/'model.tar';executable.export_library(str(archive))
        archives[policy]=archive;mappings[policy]=mapping
        print('Built',policy,archive,flush=True)
    if args.prepare_only:
        return
    session=rpc.connect(args.host,args.port,session_timeout=1800)
    name=f'switch_{uuid.uuid4().hex}.so';session.upload(bytearray(args.extension.read_bytes()),name)
    extension_module = session.load_module(name)
    extension = {key: session.get_function(key) for key in
                 ("poc_reset", "poc_stats", "poc_switch_cost")}
    extension['poc_reset'](True)
    switch_costs=[json.loads(str(extension['poc_switch_cost'](50))) for _ in range(5)]
    (args.output/'switch-costs.json').write_text(json.dumps(switch_costs,indent=2)+'\n')
    results={'model_sha256':model['sha256'],'extension_sha256':hashlib.sha256(args.extension.read_bytes()).hexdigest(),
        'mechanism':'one-time configuration, explicit 4/8-task TVMBackendParallelLaunch',
        'core_policy':'permanent eight-worker pool, CPU0-7; IME launches subset CPU0-3',
        'one_remote_vm_invocation_per_inference':True,'host_switch_calls_inside_inference':0,
        'native_packing_inside_operator':True,'activation_packing_inside_operator':True,'weight_packing_inside_operator':not args.offline_weights,'static_weight_packing_cached':False,'compiler_weight_prepacked':args.offline_weights,'weight_packing':('TVM constant-folded layout transforms' if args.offline_weights else 'per inference'),
        'switch_costs':switch_costs,'policies':{},'timing_rounds':[]}
    vms={};sample=np.load(directory/'sample00.npz')
    x=tvm.nd.array(sample[f"tensor_{model['inputs'][0]['index']}"],device=session.cpu())
    for policy in args.policies:
        name=f'model_{policy}_{uuid.uuid4().hex}.tar';session.upload(bytearray(archives[policy].read_bytes()),name)
        vm=relax.VirtualMachine(session.load_module(name),session.cpu());vms[policy]=vm
        extension['poc_reset'](False)
        checks=validate_vm(vm,session.cpu(),model,directory)
        (args.output/policy/'correctness.json').write_text(json.dumps(checks,indent=2)+'\n')
        assert all(row['exact'] for row in checks),f'{policy}: TFLite boundary mismatch'
        extension['poc_reset'](True)
        vm.set_input('main',x)
        vm.invoke_stateful('main')  # All policy transitions happen within this one RPC call.
        actual=vm.get_outputs('main').numpy()
        np.testing.assert_array_equal(actual,sample[f"tensor_{model['outputs'][0]['index']}"])
        trace=json.loads(str(extension['poc_stats']()))
        assert len(trace['events'])==len(layers) and trace['final_threads']==8
        for layer,event in zip(layers,trace['events']):
            expected=mappings[policy][str(layer['operator_index_0based'])]
            assert event['kind']==expected
            assert event['cpus']==list(range(4 if expected=='ime' else 8))
            m,n,k=event['shape'];mr,nr=(8,16) if expected=='ime' else (4,32)
            tiles=((m+mr-1)//mr)*((n+nr-1)//nr)
            assert sum(event['worker_tiles'])==tiles
            if tiles>=event['threads']:assert all(t>0 for t in event['worker_tiles'])

        (args.output/policy/'cpu-trace.json').write_text(json.dumps(trace,indent=2)+'\n')
        vm.save_function('main',f'benchmark_{policy}',x,include_return=False)
        results['policies'][policy]={'checks':len(checks),'all_exact':True,'gemm_backend_by_operator':mappings[policy],
            'cpu_trace':trace,'seconds':[]}
        (args.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        print(policy, len(checks),'checks passed; CPU trace verified',flush=True)
    extension['poc_reset'](False)
    for round_index in range(3):
        order=list(args.policies)
        if round_index%2:order.reverse()
        for policy in order:
            seconds=list(vms[policy].time_evaluator(f'benchmark_{policy}',session.cpu(),number=1,repeat=7,min_repeat_ms=100)().results)
            results['policies'][policy]['seconds'].extend(seconds)
            results['timing_rounds'].append({'round':round_index,'policy':policy,'seconds':seconds})
            print('Timed',round_index,policy,flush=True)
    results['final_runtime_threads']=session.get_function('runtime.NumThreads')()
    assert results['final_runtime_threads']==8
    for row in results['policies'].values():row['median_seconds']=float(np.median(row['seconds']))
    (args.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({policy:row['median_seconds'] for policy,row in results['policies'].items()}),flush=True)


if __name__=='__main__':main()
