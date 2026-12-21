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
"""Finite layer-9 tile/worker sweep with exact checks and held-out confirmation."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import uuid
import numpy as np
import tvm
from tvm import relax,rpc
from tvm.script import tir as T

LAYER=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAYER))
import run as base
from check_epilogue import check_requant_boundaries
from weight_layout import FoldCPUWeightPacking
from fused_pack import fused_im2col_pack

OPS=2*64*64*576
BASELINE={'rvv':[4,32,8,0],'ime':[8,16,4,0]}
ORDERS={0:'N-major contiguous',1:'M-major contiguous',2:'N-major cyclic'}


def candidates(kind):
    tiles=[(4,16),(8,16),(4,32)] if kind=='rvv' else [(4,16),(8,16)]
    threads=[1,2,4,8] if kind=='rvv' else [1,2,4]
    return [[m,n,t,o] for (m,n),t,o in itertools.product(tiles,threads,range(3))]


def key(config):return '_'.join(map(str,config))


def kernel(kind,raw=False):
    ashape=(8,4608) if kind=='ime' else (64,576)
    bshape=(4,9216) if kind=='ime' else (2,18432)
    bdtype='int8' if kind=='ime' else 'int16'
    symbol=('poc.layer9.tuned_raw.' if raw else 'poc.layer9.tuned.')+kind
    if raw:
        @T.prim_func
        def main(A:T.Buffer(ashape,'uint8'),B:T.Buffer(bshape,bdtype),cfg:T.Buffer((4,),'int32'),C:T.Buffer((64,64),'int32')):
            T.evaluate(T.call_packed(symbol,A,B,cfg,C))
    else:
        @T.prim_func
        def main(A:T.Buffer(ashape,'uint8'),B:T.Buffer(bshape,bdtype),bias:T.Buffer((64,),'int32'),mult:T.Buffer((64,),'int32'),shift:T.Buffer((64,),'int32'),quant:T.Buffer((3,),'int32'),cfg:T.Buffer((4,),'int32'),C:T.Buffer((64,64),'int8')):
            T.evaluate(T.call_packed(symbol,A,B,bias,mult,shift,quant,cfg,C))
    return main.with_attr('poc.cpu_weight_layout',kind).with_attr('tir.is_scheduled',True)


def build(kind,layer,directory,folder,fixed=None):
    weights,bias,mult,shift,zero,bounds=base.layer_parameters(layer,directory)
    ashape=(8,4608) if kind=='ime' else (64,576)
    bb=relax.BlockBuilder()
    pack=bb.add_func(fused_im2col_pack(kind).with_attr('tir.is_scheduled',True).with_attr('global_symbol','pack'),'pack')
    full=bb.add_func(kernel(kind).with_attr('global_symbol','compute'),'compute')
    raw=bb.add_func(kernel(kind,True).with_attr('global_symbol','raw_compute'),'raw_compute')
    for scope in ['main','raw']:
        x=relax.Var('input',relax.TensorStructInfo((1,8,8,64) if scope=='main' else ashape,'int8' if scope=='main' else 'uint8'))
        cfg=relax.Var('config',relax.TensorStructInfo((4,),'int32')) if fixed is None else relax.const(np.array(fixed,dtype='int32'))
        with bb.function(scope,[x,cfg] if fixed is None else [x]):
            with bb.dataflow():
                a=bb.emit(relax.call_tir(pack,[x],relax.TensorStructInfo(ashape,'uint8'))) if scope=='main' else x
                args=[a,relax.const(weights.reshape(64,576))]
                if scope=='main':args.extend([relax.const(bias),relax.const(mult),relax.const(shift),relax.const(np.array([zero,*bounds],dtype='int32'))])
                args.append(cfg)
                result=bb.emit_output(relax.call_tir(full if scope=='main' else raw,args,relax.TensorStructInfo((64,64),'int8' if scope=='main' else 'int32')))
            bb.emit_func_output(result)
    mod=FoldCPUWeightPacking(bb.get())
    text=mod.script();assert not any(op in text for op in ('R.permute_dims(','R.nn.pad(','R.astype('))
    folder.mkdir(parents=True,exist_ok=True);(folder/'module.relax').write_text(text)
    executable=base.compile_model(mod,base.target(8));archive=folder/'module.tar';executable.export_library(str(archive))
    return archive


def load_vm(session,path):
    name=uuid.uuid4().hex+'.tar';session.upload(bytearray(path.read_bytes()),name)
    return relax.VirtualMachine(session.load_module(name),session.cpu())


def invoke(vm,name,*args):
    vm.set_input(name,*args);vm.invoke_stateful(name);return vm.get_outputs(name).numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=9090)
    p.add_argument('--output',type=Path,default=Path('artifacts/pr18243/layer9/tuning'))
    p.add_argument('--extension',type=Path,default=Path('policy.so'))
    p.add_argument('--references',type=Path,default=LAYER.parent/'reference/resnet8-validation32')
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    model=json.loads((args.references/'model.json').read_text());layer=model['operators'][9]
    oracle=json.loads((args.references/'oracle.json').read_text())
    assert model['sha256']==oracle['model_sha256']=='3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415'
    weights,bias,mult,shift,zero,bounds=base.layer_parameters(layer,args.references)
    images=[];rawcases=[]
    for index,entry in enumerate(oracle['samples']):
        path=args.references/entry['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        sample=np.load(path);x=sample[f"tensor_{layer['inputs'][0]['index']}"]
        acc=base.reference_convolution(x,weights,layer).reshape(64,64)
        expected=base.requantize_numpy(acc+bias,mult,shift,zero,bounds)
        np.testing.assert_array_equal(expected,sample[f"tensor_{layer['outputs'][0]['index']}"].reshape(64,64))
        images.append((entry['path'],x,expected))
        if index in (0,31):rawcases.append((entry['path'],base.im2col_numpy(x),acc))
    rng=np.random.default_rng(42)
    for name,x in [('random-input',rng.integers(-128,128,(1,8,8,64),dtype='int8')),('high-input',np.full((1,8,8,64),127,dtype='int8')),('low-input',np.full((1,8,8,64),-128,dtype='int8')),('alternating-input',np.resize(np.array([-128,127],dtype='int8'),(1,8,8,64)))]:
        acc=base.reference_convolution(x,weights,layer).reshape(64,64)
        images.append((name,x,base.requantize_numpy(acc+bias,mult,shift,zero,bounds)))
    for name,a in [('random-A',rng.integers(0,256,(64,576),dtype='uint8')),('high-A',np.full((64,576),255,dtype='uint8')),('zero-A',np.zeros((64,576),dtype='uint8')),('alternating-A',np.broadcast_to(np.arange(576)%2*255,(64,576)).astype('uint8'))]:
        rawcases.append((name,a,a.astype('int64')@weights.reshape(64,576).astype('int64').T))
    archives={kind:build(kind,layer,args.references,out/kind/'search') for kind in ['rvv','ime']}
    if args.prepare_only:
        return
    session=rpc.connect('127.0.0.1',args.port,session_timeout=3600)
    name='tuning_'+uuid.uuid4().hex+'.so';session.upload(bytearray(args.extension.read_bytes()),name)
    extension_module = session.load_module(name)
    # TVM 0.18 loads the registrations into the RPC server's global registry.
    ext = {key: session.get_function(key) for key in
           ("poc_reset", "poc_stats", "poc_test_requant", "poc_test_requant_vector")}
    ext["poc_reset"](False)
    device=session.cpu()
    q31=check_requant_boundaries(ext,device,True);(out/'q31-checks.json').write_text(json.dumps(q31,indent=2)+'\n')
    remote_images=[(name,tvm.nd.array(x,device=device),want) for name,x,want in images]
    vms={kind:load_vm(session,path) for kind,path in archives.items()}
    remote_raw={kind:[(name,tvm.nd.array(base.packed_a(a,kind),device=device),want) for name,a,want in rawcases] for kind in ['rvv','ime']}
    work=[(kind,cfg) for kind in ['rvv','ime'] for cfg in candidates(kind)];random.Random(2026).shuffle(work)
    rows={kind:{} for kind in ['rvv','ime']};config_tensors={}
    for position,(kind,cfg) in enumerate(work):
        ident=key(cfg);tensor=tvm.nd.array(np.array(cfg,dtype='int32'),device=device);config_tensors[(kind,ident)]=tensor
        vm=vms[kind];checks=[]
        for sample,x,want in remote_images:
            np.testing.assert_array_equal(invoke(vm,'main',x,tensor),want)
            checks.append({'sample':sample,'stage':'full INT8 convolution','exact':True})
        for sample,a,want in remote_raw[kind]:
            for call in range(2):
                np.testing.assert_array_equal(invoke(vm,'raw',a,tensor),want)
                checks.append({'sample':sample,'stage':'INT32 GEMM','call':call,'exact':True})
        ext['poc_reset'](True);invoke(vm,'main',remote_images[0][1],tensor)
        trace=json.loads(str(ext['poc_stats']()));assert len(trace['events'])==1 and trace['final_threads']==8
        event=trace['events'][0];assert event['threads']==cfg[2] and event['cpus']==list(range(cfg[2]))
        assert all(x>0 for x in event['worker_tiles']) and sum(event['worker_tiles'])==(64//cfg[0])*(64//cfg[1])
        ext['poc_reset'](False)
        bench='bench_'+ident;vm.save_function('main',bench,remote_images[0][1],tensor,include_return=False)
        times=list(vm.time_evaluator(bench,device,number=1,repeat=3,min_repeat_ms=20)().results)
        folder=out/kind/ident;folder.mkdir(parents=True,exist_ok=True)
        (folder/'correctness.json').write_text(json.dumps(checks,indent=2)+'\n');(folder/'cpu-trace.json').write_text(json.dumps(trace,indent=2)+'\n')
        row={'config':cfg,'order':ORDERS[cfg[3]],'exact_checks':len(checks),'screen_seconds':times,'screen_median_us':float(np.median(times))*1e6,'final_seconds':[]}
        rows[kind][ident]=row
        (out/'screening.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(position+1,len(work),kind,cfg,'exact',len(checks),'us',round(row['screen_median_us'],3),flush=True)
    finalists=[]
    for kind in rows:
        chosen=sorted(rows[kind],key=lambda k:rows[kind][k]['screen_median_us'])[:3]
        baseline=key(BASELINE[kind])
        if baseline not in chosen:chosen.append(baseline)
        finalists.extend((kind,ident) for ident in chosen)
    for round_index in range(3):
        order=list(finalists);random.Random(100+round_index).shuffle(order)
        for kind,ident in order:
            seconds=list(vms[kind].time_evaluator('bench_'+ident,device,number=1,repeat=5,min_repeat_ms=100)().results)
            rows[kind][ident]['final_seconds']+=seconds
        print('Finalist round',round_index,flush=True)
    selected={};selected_vms={};baseline_vms={};selected_checks={}
    for kind in rows:
        eligible=[ident for k,ident in finalists if k==kind]
        best=min(eligible,key=lambda ident:np.median(rows[kind][ident]['final_seconds']))
        cfg=rows[kind][best]['config'];selected[kind]={'config':cfg,'key':best,'baseline_key':key(BASELINE[kind])}
        archive=build(kind,layer,args.references,out/kind/'selected',fixed=cfg)
        vm=load_vm(session,archive);selected_vms[kind]=vm;checks=[]
        for sample,x,want in remote_images:
            np.testing.assert_array_equal(invoke(vm,'main',x),want);checks.append({'sample':sample,'stage':'frozen full INT8','exact':True})
        for sample,a,want in remote_raw[kind]:
            np.testing.assert_array_equal(invoke(vm,'raw',a),want);checks.append({'sample':sample,'stage':'frozen INT32 GEMM','exact':True})
        if cfg==BASELINE[kind]:
            baseline_vms[kind]=vm
        else:
            baseline_archive=build(kind,layer,args.references,out/kind/'baseline-frozen',fixed=BASELINE[kind])
            baseline_vms[kind]=load_vm(session,baseline_archive)
        selected[kind]['same_policy_as_baseline']=cfg==BASELINE[kind]
        baseline_vms[kind].save_function('main','bench_baseline',remote_images[0][1],include_return=False)
        selected_checks[kind]=checks
        (out/kind/'selected/correctness.json').write_text(json.dumps(checks,indent=2)+'\n')
        vm.save_function('main','bench_selected',remote_images[0][1],include_return=False)
        selected[kind]['confirmation_seconds']=[];selected[kind]['baseline_confirmation_seconds']=[]
    # Hold out confirmation from selection and alternate winner/baseline order.
    for round_index in range(3):
        for kind in ['rvv','ime'] if round_index%2==0 else ['ime','rvv']:
            order=['selected','baseline'] if round_index%2==0 else ['baseline','selected']
            for which in order:
                vm=selected_vms[kind] if which=='selected' else baseline_vms[kind]
                func='bench_selected' if which=='selected' else 'bench_baseline'
                values=list(vm.time_evaluator(func,device,number=1,repeat=5,min_repeat_ms=100)().results)
                selected[kind]['confirmation_seconds' if which=='selected' else 'baseline_confirmation_seconds']+=values
        print('Confirmation round',round_index,flush=True)
    for kind,item in selected.items():
        item['median_us']=float(np.median(item['confirmation_seconds']))*1e6
        item['baseline_median_us']=float(np.median(item['baseline_confirmation_seconds']))*1e6
        if item['same_policy_as_baseline']:
            item['repeat_group_medians_us']=[item['median_us'],item['baseline_median_us']]
            item['median_us']=item['baseline_median_us']=float(np.median(item['confirmation_seconds']+item['baseline_confirmation_seconds']))*1e6
        item['speedup']=1.0 if item['same_policy_as_baseline'] else item['baseline_median_us']/item['median_us']
        item['gops']=OPS/(item['median_us']*1e3)
    report={'model_sha256':model['sha256'],'operator_index':9,'gemm_mnk':[64,64,576],'integer_ops':OPS,
        'extension_sha256':hashlib.sha256(args.extension.read_bytes()).hexdigest(),'candidate_count':len(work),
        'packing':'fixed compiler-packed weights and fused RVV8 activation packing; adapters read same buffers',
        'epilogue':'fixed exact RVV requantization, per-worker tile; no changes across candidates',
        'selection':'full-layer latency;3x20ms screening;top3/backend plus baseline;15 finalist samples; separate15-sample winner/baseline confirmation',
        'search_type':'finite grid, not a MetaSchedule evolutionary search','orders':ORDERS,'baseline':BASELINE,
        'candidates':rows,'selected':selected,'selected_exact_checks':{k:len(v) for k,v in selected_checks.items()},
        'candidate_exact_checks':sum(row['exact_checks'] for bykind in rows.values() for row in bykind.values()),
        'final_pool_threads':session.get_function('runtime.NumThreads')()}
    assert report['final_pool_threads']==8
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(selected,indent=2),flush=True)

if __name__=='__main__':main()
