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
"""Focused operator-9 ResNet8 benchmark with compiler-embedded packed weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import uuid
import numpy as np
import tvm
from tvm import relax,rpc
from tvm.script import tir as T

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from benchmark_dense import target
from qnn_conv import layer_parameters,primitive_functions,reference_convolution,requantize_numpy
from resnet8_model import compile_model
from policy import annotate,LowerCPUExecutionPolicy
from weight_layout import FoldCPUWeightPacking
from fused_pack import fused_im2col_pack

M,N,K=64,64,576
OPS=2*M*N*K
SCOPES=['raw','gemm','conv','conv_policy','im2col','requant']


def gemm_func(kind,raw=False):
    ashape=(8,4608) if raw and kind=='ime' else (M,K)
    bshape=(4,9216) if kind=='ime' else (2,18432)
    bdtype='int8' if kind=='ime' else 'int16'
    symbol=('poc.layer9.raw.' if raw else 'poc.prepacked.')+kind
    @T.prim_func
    def main(A:T.Buffer(ashape,'uint8'),B:T.Buffer(bshape,bdtype),C:T.Buffer((M,N),'int32')):
        T.evaluate(T.call_packed(symbol,A,B,C))
    return main.with_attr('poc.cpu_weight_layout',kind)


def epilogue_func(kind,vector=False):
    ashape=(8,4608) if kind=='ime' else (M,K)
    bshape=(4,9216) if kind=='ime' else (2,18432)
    bdtype='int8' if kind=='ime' else 'int16'
    symbol=('poc.layer9.vector_epilogue.' if vector else 'poc.layer9.epilogue.')+kind
    @T.prim_func
    def main(A:T.Buffer(ashape,'uint8'),B:T.Buffer(bshape,bdtype),
             bias:T.Buffer((64,),'int32'),mult:T.Buffer((64,),'int32'),
             shift:T.Buffer((64,),'int32'),quant:T.Buffer((3,),'int32'),
             C:T.Buffer((M,N),'int8')):
        T.evaluate(T.call_packed(symbol,A,B,bias,mult,shift,quant,C))
    return main.with_attr('poc.cpu_weight_layout',kind)


def build_layer(layer,directory,kind,out,fused=False,epilogue=False,vector=False):
    weights,bias,mult,shift,zero,bounds=layer_parameters(layer,directory)
    im2col,_,post=primitive_functions(layer)
    if fused:im2col=fused_im2col_pack(kind)
    bb=relax.BlockBuilder()
    funcs={'im2col':im2col,'requant':post,'gemm':gemm_func(kind),'raw':gemm_func(kind,True),
           'policy':annotate(gemm_func(kind),'ime4' if kind=='ime' else 'rvv8')}
    if fused:funcs['pack_policy']=annotate(im2col,'rvv8')
    if epilogue:funcs['epilogue']=epilogue_func(kind,vector)
    if vector:funcs['epilogue_scalar']=epilogue_func(kind,False)
    gv={name:bb.add_func(func.with_attr('tir.is_scheduled',True).with_attr('global_symbol',name+'_kernel'),name+'_kernel') for name,func in funcs.items()}
    for scope in SCOPES+['debug']:
        shape=((8,4608) if kind=='ime' else (M,K)) if scope in ('raw','epi_raw') else ((M,K) if scope=='gemm' else ((M,N) if scope=='requant' else tuple(layer['inputs'][0]['shape'])))
        dtype='int32' if scope=='requant' else ('uint8' if scope in ('raw','gemm','epi_raw') else 'int8')
        x=relax.Var('input',relax.TensorStructInfo(shape,dtype))
        with bb.function('main_'+scope,[x]):
            with bb.dataflow():
                if scope=='requant':
                    value=bb.emit(relax.call_tir(gv['requant'],[x,relax.const(bias),relax.const(mult),relax.const(shift)],relax.TensorStructInfo((M,N),'int8')))
                else:
                    pack_key='pack_policy' if fused and scope=='conv_policy' else 'im2col'
                    ashape=(8,4608) if fused and kind=='ime' else (M,K)
                    a=x if scope in ('raw','gemm','epi_raw') else bb.emit(relax.call_tir(gv[pack_key],[x],relax.TensorStructInfo(ashape,'uint8')))
                    if scope=='im2col':value=a
                    else:
                        if epilogue and scope in ('conv','conv_policy','epi_raw','conv_scalar'):
                            params=[a,relax.const(weights.reshape(N,K)),relax.const(bias),relax.const(mult),relax.const(shift),relax.const(np.array([zero,*bounds],dtype='int32'))]
                            value=bb.emit(relax.call_tir(gv['epilogue_scalar' if scope=='conv_scalar' else 'epilogue'],params,relax.TensorStructInfo((M,N),'int8')))
                        else:
                            callee=gv['raw' if scope=='raw' or (fused and scope not in ('raw','gemm')) else ('policy' if scope=='conv_policy' else 'gemm')]
                            acc=bb.emit(relax.call_tir(callee,[a,relax.const(weights.reshape(N,K))],relax.TensorStructInfo((M,N),'int32')))
                            value=acc
                            if scope in ('conv','conv_policy','debug'):
                                y=bb.emit(relax.call_tir(gv['requant'],[acc,relax.const(bias),relax.const(mult),relax.const(shift)],relax.TensorStructInfo((M,N),'int8')))
                                value=relax.Tuple([a,acc,y]) if scope=='debug' else y
                result=bb.emit_output(value)
            bb.emit_func_output(result)
    original=bb.get();(out/'before-weight-fold.relax').write_text(original.script())
    graph=LowerCPUExecutionPolicy(FoldCPUWeightPacking(original))
    text=graph.script()
    assert not any(op in text for op in ('R.permute_dims(','R.nn.pad(','R.astype('))
    (out/'model.relax').write_text(text)
    executable=compile_model(graph,target(8));archive=out/'layer.tar';executable.export_library(str(archive))
    return archive


def im2col_numpy(x):
    # Test-only input preparation for the GEMM scopes; never used by deployed conv.
    padded=np.pad(x.astype('int16')+128,((0,0),(1,1),(1,1),(0,0)))
    return np.stack([padded[0,h:h+3,w:w+3,:].reshape(K) for h in range(8) for w in range(8)]).astype('uint8')


def packed_a(a,kind):
    return np.ascontiguousarray(a.reshape(8,8,K//8,8).transpose(0,2,1,3).reshape(8,4608)) if kind=='ime' else a


def invoke(vm,name,array,device):
    vm.set_input('main_'+name,tvm.nd.array(array,device=device));vm.invoke_stateful('main_'+name)
    return vm.get_outputs('main_'+name)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=9090)
    p.add_argument('--fused',action='store_true')
    p.add_argument('--epilogue',action='store_true')
    p.add_argument('--vector-epilogue',action='store_true')
    p.add_argument('--references',type=Path,default=HERE/'reference/resnet8-validation32')
    p.add_argument('--extension',type=Path,default=Path('policy.so'))
    p.add_argument('--output',type=Path,default=Path('artifacts/pr18243/layer9'))
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if args.vector_epilogue:args.epilogue=True;SCOPES.append('conv_scalar')
    if args.epilogue:
        args.fused=True;SCOPES.append('epi_raw')
    out=args.output/('vector-epilogue' if args.vector_epilogue else ('epilogue' if args.epilogue else ('fused' if args.fused else '')));out.mkdir(parents=True,exist_ok=True)
    model=json.loads((args.references/'model.json').read_text());layer=model['operators'][9]
    assert layer['operator_index_0based']==9 and layer['kind']=='CONV_2D'
    weights,bias,mult,shift,zero,bounds=layer_parameters(layer,args.references)
    # Prove the epilogue's int32 left-shift domain for every possible uint8 A.
    wb=weights.reshape(N,K).astype('int64')
    lower=255*np.minimum(wb,0).sum(axis=1)+bias
    upper=255*np.maximum(wb,0).sum(axis=1)+bias
    scale=np.left_shift(np.int64(1),np.maximum(shift,0))
    assert np.all(lower*scale>=-(1<<31)) and np.all(upper*scale<=(1<<31)-1)

    oracle=json.loads((args.references/'oracle.json').read_text())
    assert model['sha256']==oracle['model_sha256']=='3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415'
    samples=[]
    for entry in oracle['samples']:
        path=args.references/entry['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        sample=np.load(path);x=sample[f"tensor_{layer['inputs'][0]['index']}"]
        expected=sample[f"tensor_{layer['outputs'][0]['index']}"].reshape(M,N)
        acc=reference_convolution(x,weights,layer).reshape(M,N)
        y=requantize_numpy(acc+bias,mult,shift,zero,bounds)
        np.testing.assert_array_equal(y,expected)
        a=im2col_numpy(x)
        np.testing.assert_array_equal(a.astype('int64')@weights.reshape(N,K).astype('int64').T,acc)
        samples.append((entry['path'],x,a,acc.astype('int32'),expected))
    archives={}
    for kind in ['rvv','ime']:
        folder=out/kind;folder.mkdir(exist_ok=True);archives[kind]=build_layer(layer,args.references,kind,folder,args.fused,args.epilogue,args.vector_epilogue)
        print('Built',kind,flush=True)
    if args.prepare_only:
        return
    session=rpc.connect('127.0.0.1',args.port,session_timeout=1800)
    name='layer9_'+uuid.uuid4().hex+'.so';session.upload(bytearray(args.extension.read_bytes()),name)
    extension_module = session.load_module(name)
    # TVM 0.18 loads the registrations into the RPC server's global registry.
    ext = {key: session.get_function(key) for key in
           ("poc_reset", "poc_stats", "poc_test_requant", "poc_test_requant_vector")}
    ext["poc_reset"](False)
    device=session.cpu();vms={};results={}
    if args.epilogue:
        from check_epilogue import check_requant_boundaries
        q31checks=check_requant_boundaries(ext,device,args.vector_epilogue)
        (out/'q31-boundary-checks.json').write_text(json.dumps(q31checks,indent=2)+'\n')
        print(len(q31checks),'Q31 boundary batches passed',flush=True)
    for kind,path in archives.items():
        name=kind+uuid.uuid4().hex+'.tar';session.upload(bytearray(path.read_bytes()),name)
        vm=relax.VirtualMachine(session.load_module(name),device);vms[kind]=vm;checks=[]
        for sample_name,x,a,acc,expected in samples:
            for scope,arg,want in [('raw',packed_a(a,kind),acc),('gemm',a,acc),('conv',x,expected),('conv_policy',x,expected),('im2col',x,packed_a(a,kind) if args.fused else a),('requant',acc,expected)]:
                got=invoke(vm,scope,arg,device).numpy();np.testing.assert_array_equal(got,want)
                checks.append({'sample':sample_name,'scope':scope,'exact':True})
            debug=invoke(vm,'debug',x,device)
            for stage,got,want in zip(['im2col','accumulator','quantized'],debug,[packed_a(a,kind) if args.fused else a,acc,expected]):
                np.testing.assert_array_equal(got.numpy(),want);checks.append({'sample':sample_name,'scope':'debug_'+stage,'exact':True})
        # Full-range and overwrite checks at the GEMM boundary with real model weights.
        rng=np.random.default_rng(42)
        for case,a in [('random',rng.integers(0,256,(M,K),dtype='uint8')),('extremes',np.full((M,K),255,dtype='uint8')),('zeros',np.zeros((M,K),dtype='uint8')),('alternating',np.broadcast_to(np.arange(K)%2*255,(M,K)).astype('uint8'))]:
            want=a.astype('int64')@weights.reshape(N,K).astype('int64').T
            for scope,arg in [('raw',packed_a(a,kind)),('gemm',a)]:
                for call in range(2):
                    np.testing.assert_array_equal(invoke(vm,scope,arg,device).numpy(),want)
                    checks.append({'case':case,'scope':scope,'call':call,'exact':True})
        if args.epilogue:
            for sample_name,x,a,acc,expected in samples:
                np.testing.assert_array_equal(invoke(vm,'epi_raw',packed_a(a,kind),device).numpy(),expected)
                checks.append({'sample':sample_name,'scope':'epi_raw','exact':True})
            for case,a in [('random',rng.integers(0,256,(M,K),dtype='uint8')),('extremes',np.full((M,K),255,dtype='uint8')),('zeros',np.zeros((M,K),dtype='uint8')),('alternating',np.broadcast_to(np.arange(K)%2*255,(M,K)).astype('uint8'))]:
                acc=a.astype('int64')@weights.reshape(N,K).astype('int64').T
                want=requantize_numpy(acc+bias,mult,shift,zero,bounds)
                for call in range(2):
                    np.testing.assert_array_equal(invoke(vm,'epi_raw',packed_a(a,kind),device).numpy(),want)
                    checks.append({'case':case,'scope':'epi_raw','call':call,'exact':True})
        if args.vector_epilogue:
            for sample_name,x,a,acc,expected in samples:
                np.testing.assert_array_equal(invoke(vm,'conv_scalar',x,device).numpy(),expected)
                checks.append({'sample':sample_name,'scope':'conv_scalar','exact':True})
        (out/kind/'correctness.json').write_text(json.dumps(checks,indent=2)+'\n')
        # Validate useful work on exactly the intended CPU subset.
        _,x,a,acc,expected=samples[0]
        for scope,arg in [('raw',packed_a(a,kind)),('gemm',a),('conv',x),('conv_policy',x)]:
            ext['poc_reset'](True);invoke(vm,scope,arg,device)
            trace=json.loads(str(ext['poc_stats']()));assert len(trace['events'])==1
            e=trace['events'][0];assert e['cpus']==list(range(4 if kind=='ime' else 8))
            assert all(t>0 for t in e['worker_tiles']) and trace['final_threads']==8
            (out/kind/(scope+'-trace.json')).write_text(json.dumps(trace,indent=2)+'\n')
        ext['poc_reset'](False)
        for scope,arg in [('raw',packed_a(a,kind)),('gemm',a),('conv',x),('conv_policy',x),('im2col',x),('requant',acc)]:
            vm.save_function('main_'+scope,'bench_'+scope,tvm.nd.array(arg,device=device),include_return=False)
        if args.epilogue:
            vm.save_function('main_epi_raw','bench_epi_raw',tvm.nd.array(packed_a(a,kind),device=device),include_return=False)
        if args.vector_epilogue:
            vm.save_function('main_conv_scalar','bench_conv_scalar',tvm.nd.array(x,device=device),include_return=False)
        results[kind]={'exact_checks':len(checks),'seconds':{scope:[] for scope in SCOPES}}
        print(kind,len(checks),'exact checks; worker placement verified',flush=True)
    for round_index in range(3):
        kinds=['rvv','ime'] if round_index%2==0 else ['ime','rvv']
        for scope in SCOPES:
            for kind in kinds:
                seconds=list(vms[kind].time_evaluator('bench_'+scope,device,number=1,repeat=5,min_repeat_ms=100)().results)
                results[kind]['seconds'][scope]+=seconds
        print('Timed round',round_index,flush=True)
    for kind,row in results.items():
        row['median_us']={scope:float(np.median(values))*1e6 for scope,values in row['seconds'].items()}
        row['gops']={scope:OPS/(us*1e3) for scope,us in row['median_us'].items() if scope in ('raw','gemm','conv','conv_policy','epi_raw','conv_scalar')}
    report={'model_sha256':model['sha256'],'operator_index_0based':9,'gemm_mnk':[M,N,K],'integer_ops':OPS,
        'fused_im2col_activation_pack':args.fused,'fused_tile_epilogue':args.epilogue,'vector_epilogue':args.vector_epilogue,'quantized_left_shift_domain_proven_for_all_uint8_inputs':True,'activation_packing_threads':8 if args.fused else 'backend thread count',
        'extension_sha256':hashlib.sha256(args.extension.read_bytes()).hexdigest(),
        'weights':'TVM compiler constant-folded, embedded in exported model',
        'scope_notes':{'raw':'prepacked A/B, direct C; one TVM parallel launch; VM/FFI dispatch and per-worker affinity gate included',
        'gemm':'im2col input already provided; includes native A packing, GEMM and C copy',
        'conv':'INT8 input through im2col, A packing, GEMM, bias and integer requantization',
        'conv_policy':'same conv plus generated-entry eight-worker affinity audit',
        'im2col':'isolated im2col VM function','requant':'isolated bias and integer requantization VM function'},
        'reference':'32 saved TFLite BUILTIN_REF layer boundaries; independent spatial int64 convolution and integer requantization; additional GEMM full-range/overwrite checks',
        'timing':'15 samples per scope/backend, alternating backend order over three rounds; network/input transfer and tracing excluded',
        'results':results,'final_pool_threads':session.get_function('runtime.NumThreads')()}
    if args.fused:
        report['scope_notes'].update(conv='INT8 input -> one parallel RVV8 im2col/activation-layout pack -> direct-C native GEMM -> unchanged bias and requantization',
            conv_policy='same fused convolution plus generated-entry eight-worker affinity audit on the pack kernel',
            im2col='fused im2col plus backend activation-layout packing; eight RVV-capable workers for both backends')
    if args.epilogue:
        report['scope_notes'].update(conv='fused RVV8 activation packing -> backend GEMM + worker-local bias/Q31 epilogue -> direct INT8 output; no full INT32 accumulator',
            conv_policy='same epilogue-fused conv plus entry affinity audit on the pack kernel',
            epi_raw='prepacked A/B, GEMM and tile-local exact Q31 epilogue; VM/FFI and placement gates included')
    if args.vector_epilogue:report['scope_notes'].update(vector_epilogue='RVV integer widening multiply, explicit Q31 rounding and non-saturating narrowing; rounding-mode CSR unchanged',conv_scalar='paired scalar epilogue control in the same VM session; identical packing, weights, quantization and native placement gates')
    assert report['final_pool_threads']==8
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v['median_us'] for k,v in results.items()},indent=2),flush=True)

if __name__=='__main__':main()
