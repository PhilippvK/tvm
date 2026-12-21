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
"""Controlled comparison of fixed-width and tile-matched RVV weight packing."""
import argparse
import hashlib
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
PROFILES={'baseline_4x32_b32':[4,32,8,0,32],'control_8x16_b32':[8,16,8,0,32],'candidate_8x16_b16':[8,16,8,0,16]}
OPS=2*64*64*576


def kernel(block,raw=False):
    bshape=(64//block,576*block)
    symbol='poc.layer9.tuned_raw.rvv' if raw else 'poc.layer9.tuned.rvv'
    if raw:
        @T.prim_func
        def main(A:T.Buffer((64,576),'uint8'),B:T.Buffer(bshape,'int16'),cfg:T.Buffer((5,),'int32'),C:T.Buffer((64,64),'int32')):
            T.evaluate(T.call_packed(symbol,A,B,cfg,C))
    else:
        @T.prim_func
        def main(A:T.Buffer((64,576),'uint8'),B:T.Buffer(bshape,'int16'),bias:T.Buffer((64,),'int32'),mult:T.Buffer((64,),'int32'),shift:T.Buffer((64,),'int32'),quant:T.Buffer((3,),'int32'),cfg:T.Buffer((5,),'int32'),C:T.Buffer((64,64),'int8')):
            T.evaluate(T.call_packed(symbol,A,B,bias,mult,shift,quant,cfg,C))
    return main.with_attr('poc.cpu_weight_layout','rvv').with_attr('poc.cpu_weight_block',block).with_attr('tir.is_scheduled',True)


def build(profile,config,layer,directory,out):
    w,b,m,s,z,bounds=base.layer_parameters(layer,directory)
    block=config[4];bb=relax.BlockBuilder()
    pack=bb.add_func(fused_im2col_pack('rvv').with_attr('tir.is_scheduled',True).with_attr('global_symbol','pack'),'pack')
    full=bb.add_func(kernel(block).with_attr('global_symbol','compute'),'compute')
    raw=bb.add_func(kernel(block,True).with_attr('global_symbol','raw_compute'),'raw_compute')
    cfg=relax.const(np.array(config,dtype='int32'))
    for scope in ['main','raw']:
        x=relax.Var('input',relax.TensorStructInfo((1,8,8,64) if scope=='main' else (64,576),'int8' if scope=='main' else 'uint8'))
        with bb.function(scope,[x]):
            with bb.dataflow():
                a=bb.emit(relax.call_tir(pack,[x],relax.TensorStructInfo((64,576),'uint8'))) if scope=='main' else x
                args=[a,relax.const(w.reshape(64,576))]
                if scope=='main':args.extend([relax.const(b),relax.const(m),relax.const(s),relax.const(np.array([z,*bounds],dtype='int32'))])
                args.append(cfg)
                y=bb.emit_output(relax.call_tir(full if scope=='main' else raw,args,relax.TensorStructInfo((64,64),'int8' if scope=='main' else 'int32')))
            bb.emit_func_output(y)
    mod=FoldCPUWeightPacking(bb.get());text=mod.script()
    assert not any(op in text for op in ('R.permute_dims(','R.nn.pad(','R.astype('))
    out.mkdir(parents=True,exist_ok=True);(out/'module.relax').write_text(text)
    archive=out/'module.tar';base.compile_model(mod,base.target(8)).export_library(str(archive))
    return archive


def invoke(vm,name,arg):
    vm.set_input(name,arg);vm.invoke_stateful(name);return vm.get_outputs(name).numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=9090)
    p.add_argument('--references',type=Path,default=LAYER.parent/'reference/resnet8-validation32')
    p.add_argument('--extension',type=Path,default=Path('policy.so'))
    p.add_argument('--output',type=Path,default=Path('artifacts/pr18243/layer9/layout'))
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    model=json.loads((args.references/'model.json').read_text());layer=model['operators'][9]
    oracle=json.loads((args.references/'oracle.json').read_text());assert model['sha256']==oracle['model_sha256']=='3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415'
    w,b,m,s,z,bounds=base.layer_parameters(layer,args.references);images=[];rawcases=[]
    for index,entry in enumerate(oracle['samples']):
        path=args.references/entry['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        data=np.load(path);x=data[f"tensor_{layer['inputs'][0]['index']}"]
        acc=base.reference_convolution(x,w,layer).reshape(64,64)
        y=base.requantize_numpy(acc+b,m,s,z,bounds)
        np.testing.assert_array_equal(y,data[f"tensor_{layer['outputs'][0]['index']}"].reshape(64,64))
        images.append((entry['path'],x,y))
        if index in (0,31):rawcases.append((entry['path'],base.im2col_numpy(x),acc))
    rng=np.random.default_rng(42)
    for name,x in [('random-input',rng.integers(-128,128,(1,8,8,64),dtype='int8')),('high-input',np.full((1,8,8,64),127,dtype='int8')),('low-input',np.full((1,8,8,64),-128,dtype='int8')),('alternating-input',np.resize(np.array([-128,127],dtype='int8'),(1,8,8,64)))]:
        acc=base.reference_convolution(x,w,layer).reshape(64,64);images.append((name,x,base.requantize_numpy(acc+b,m,s,z,bounds)))
    for name,a in [('random-A',rng.integers(0,256,(64,576),dtype='uint8')),('high-A',np.full((64,576),255,dtype='uint8')),('zero-A',np.zeros((64,576),dtype='uint8')),('alternating-A',np.broadcast_to(np.arange(576)%2*255,(64,576)).astype('uint8'))]:
        rawcases.append((name,a,a.astype('int64')@w.reshape(64,576).astype('int64').T))
    archives={name:build(name,cfg,layer,args.references,out/name) for name,cfg in PROFILES.items()}
    if args.prepare_only:
        return
    session=rpc.connect('127.0.0.1',args.port,session_timeout=1800)
    name='layout_'+uuid.uuid4().hex+'.so';session.upload(bytearray(args.extension.read_bytes()),name)
    extension_module = session.load_module(name)
    # TVM 0.18 loads the registrations into the RPC server's global registry.
    ext = {key: session.get_function(key) for key in
           ("poc_reset", "poc_stats", "poc_test_requant", "poc_test_requant_vector")}
    ext["poc_reset"](False)
    device=session.cpu()
    q31=check_requant_boundaries(ext,device,True);(out/'q31-checks.json').write_text(json.dumps(q31,indent=2)+'\n')
    rx=[(name,tvm.nd.array(x,device=device),want) for name,x,want in images]
    ra=[(name,tvm.nd.array(a,device=device),want) for name,a,want in rawcases]
    vms={};results={}
    for profile,archive in archives.items():
        name=profile+uuid.uuid4().hex+'.tar';session.upload(bytearray(archive.read_bytes()),name)
        vm=relax.VirtualMachine(session.load_module(name),device);vms[profile]=vm;checks=[]
        for sample,x,want in rx:
            np.testing.assert_array_equal(invoke(vm,'main',x),want);checks.append({'sample':sample,'stage':'full INT8','exact':True})
        for sample,a,want in ra:
            for call in range(2):
                np.testing.assert_array_equal(invoke(vm,'raw',a),want);checks.append({'sample':sample,'stage':'raw INT32','call':call,'exact':True})
        (out/profile/'correctness.json').write_text(json.dumps(checks,indent=2)+'\n')
        ext['poc_reset'](True);invoke(vm,'main',rx[0][1]);trace=json.loads(str(ext['poc_stats']()))
        assert len(trace['events'])==1 and trace['events'][0]['cpus']==list(range(8)) and trace['final_threads']==8
        assert all(t>0 for t in trace['events'][0]['worker_tiles'])
        (out/profile/'cpu-trace.json').write_text(json.dumps(trace,indent=2)+'\n');ext['poc_reset'](False)
        vm.save_function('main','bench_main',rx[0][1],include_return=False)
        vm.save_function('raw','bench_raw',ra[0][1],include_return=False)
        results[profile]={'config':PROFILES[profile],'exact_checks':len(checks),'seconds':{'main':[],'raw':[]}}
        print(profile,len(checks),'exact checks passed',flush=True)
    rounds=[]
    for r in range(5):
        order=list(PROFILES);random.Random(2026+r).shuffle(order)
        for profile in order:
            for scope in ['main','raw']:
                values=list(vms[profile].time_evaluator('bench_'+scope,device,number=1,repeat=5,min_repeat_ms=100)().results)
                results[profile]['seconds'][scope]+=values
                rounds.append({'round':r,'profile':profile,'scope':scope,'seconds':values})
        print('Timing round',r,flush=True)
    for row in results.values():
        row['median_us']={scope:float(np.median(v))*1e6 for scope,v in row['seconds'].items()}
        row['gops']={scope:OPS/(us*1e3) for scope,us in row['median_us'].items()}
        row['iqr_us']={scope:np.quantile(np.asarray(v)*1e6,[.25,.75]).tolist() for scope,v in row['seconds'].items()}
    report={'model_sha256':model['sha256'],'operator_index':9,'gemm_mnk':[64,64,576],'integer_ops':OPS,
        'extension_sha256':hashlib.sha256(args.extension.read_bytes()).hexdigest(),'profiles':results,'timing_rounds':rounds,
        'criterion':'full layer latency','timing':'25 samples/profile/scope;5 randomized profile-order rounds; hot sample00; VM/FFI and placement included; network/input transfer excluded',
        'packing':'compiler-owned column-block layout annotation and constant folding; fixed RVV8 activation packing',
        'other_changes':'none:8 workers,N-major contiguous,exact vector epilogue for all profiles',
        'final_pool_threads':session.get_function('runtime.NumThreads')()}
    assert report['final_pool_threads']==8
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v['median_us'] for k,v in results.items()},indent=2),flush=True)

if __name__=='__main__':main()
