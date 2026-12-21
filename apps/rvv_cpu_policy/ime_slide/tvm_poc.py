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
"""TVM v0.18.0 NHWC 3x3 convolution with matched IME width-three intrinsics.

Input padding, weight packing and output layout conversion are TVM kernels.
The tensorized core calls the linked native three-tap IME helper. No im2col.
"""
import argparse
import contextlib
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import socket
import subprocess
import time
import uuid

import numpy as np
import tvm
from tvm import te, tir, relax, rpc
from tensor_intrin import register

HERE = Path(__file__).resolve().parent


def functions(h, width, ci, co, zero, kind):
    if width % 4 or co % 4:
        raise ValueError('This PoC requires width and output channels divisible by 4')
    cp = (ci + 7) // 8 * 8
    x = te.placeholder((1, h, width, ci), 'int8', name='input')
    padded_width = width+4 if kind == "guarded" else width+2
    pad = te.compute((h+2, padded_width, cp), lambda y, xx, c:
        tir.if_then_else(tir.all(y >= 1, y <= h, xx >= 1, xx <= width, c < ci),
            x[0, y-1, xx-1, c], tir.const(zero, 'int8')), name='pad')
    pad_func = te.create_prim_func([x, pad])
    w = te.placeholder((co, 3, 3, ci), 'int8', name='weights')
    wp = te.compute((co//4, 3, cp//8, 3, 4, 8), lambda no, ry, cb, rx, n, k:
        tir.if_then_else(cb*8+k < ci, w[no*4+n, ry, rx, cb*8+k], tir.const(0, 'int8')),
        name='packed_weights')
    pack_func = te.create_prim_func([w, wp])
    a = te.placeholder(pad.shape, 'int8', name='A')
    b = te.placeholder(wp.shape, 'int8', name='B')
    ry, cb = te.reduce_axis((0, 3), 'ry'), te.reduce_axis((0, cp//8), 'cb')
    rx, k = te.reduce_axis((0, 3), 'rx'), te.reduce_axis((0, 8), 'k')
    acc = te.compute((h, width//4, co//4, 4, 4), lambda y, xo, no, m, n:
        te.sum(a[y+ry, xo*4+m+rx, cb*8+k].astype('int32') *
            b[no, ry, cb, rx, n, k].astype('int32'), axis=[ry, cb, rx, k]), name='acc')
    sch = tvm.tir.Schedule(te.create_prim_func([a, b, acc]))
    block = sch.get_block('acc')
    y, xo, no, m, n, ry, cb, rx, k = sch.get_loops(block)
    sch.reorder(y, xo, no, ry, cb, m, n, rx, k)
    sch.decompose_reduction(block, ry)
    if kind == "guarded":
        # Last width tile starts at width-4 and reads through width+3.
        # padded_width=width+4 makes this a valid declared input footprint.
        outer = sch.blockize(m)
        # TVM 0.18 lacks ScheduleAnnotateBufferAccess. Widen only the
        # blockized activation read and preserve its scalar update.
        outer_name = sch.get(outer).name_hint

        def widen(node):
            if not isinstance(node, tir.Block) or node.name_hint != outer_name:
                return None
            reads = list(node.reads)
            region = list(reads[1].region)
            region[1] = tvm.ir.Range.from_min_extent(region[1].min, 8)
            reads[1] = tir.BufferRegion(reads[1].buffer, region)
            return tir.Block(node.iter_vars, reads, node.writes, node.name_hint,
                             node.body, node.init, node.alloc_buffers,
                             node.match_buffers, node.annotations)

        func = sch.mod["main"]
        body = tir.stmt_functor.ir_transform(func.body, None, widen, ["tir.Block"])
        sch = tir.Schedule(func.with_body(body))
        outer = sch.get_block(outer_name)
        sch.tensorize(outer, register(kind))
    else:
        sch.tensorize(m, register(kind))
    packed_acc = te.placeholder(acc.shape, 'int32', name='packed_acc')
    bias = te.placeholder((co,), 'int32', name='bias')
    sums = te.placeholder((co,), 'int32', name='weight_sums')
    output = te.compute((1, h, width, co), lambda batch, y, xx, c:
        packed_acc[y, xx//4, c//4, xx%4, c%4] - zero*sums[c] + bias[c], name='output')
    finish_func = te.create_prim_func([packed_acc, bias, sums, output])
    return pad_func, pack_func, sch, finish_func


def graph(h, width, ci, co, zero, kind):
    pad, pack, sch, finish = functions(h, width, ci, co, zero, kind)
    cp = (ci+7)//8*8
    bb = relax.BlockBuilder()
    funcs = {}
    for name, f in [('pad', pad), ('pack_weights', pack), ('convolve', sch.mod['main']), ('finish', finish)]:
        funcs[name] = bb.add_func(f.with_attr('global_symbol', name).with_attr('tir.is_scheduled', True), name)
    xt = relax.TensorStructInfo((1, h, width, ci), 'int8')
    wt = relax.TensorStructInfo((co, 3, 3, ci), 'int8')
    pt = relax.TensorStructInfo((h+2, width+(4 if kind == 'guarded' else 2), cp), 'int8')
    wpt = relax.TensorStructInfo((co//4, 3, cp//8, 3, 4, 8), 'int8')
    at = relax.TensorStructInfo((h, width//4, co//4, 4, 4), 'int32')
    ot = relax.TensorStructInfo((1, h, width, co), 'int32')
    for name in ('main', 'run_prepacked'):
        x = relax.Var('x', xt)
        w = relax.Var('w', wt if name == 'main' else wpt)
        bias = relax.Var('bias', relax.TensorStructInfo((co,), 'int32'))
        sums = relax.Var('sums', relax.TensorStructInfo((co,), 'int32'))
        with bb.function(name, [x, w, bias, sums]):
            with bb.dataflow():
                p = bb.emit(relax.call_tir(funcs['pad'], [x], pt))
                packed = bb.emit(relax.call_tir(funcs['pack_weights'], [w], wpt)) if name == 'main' else w
                acc = bb.emit(relax.call_tir(funcs['convolve'], [p, packed], at))
                y = bb.emit(relax.call_tir(funcs['finish'], [acc, bias, sums], ot))
                result = bb.emit_output(y)
            bb.emit_func_output(result)
    return bb.get(), sch


def reference(x, w, bias, zero):
    _, h, width, ci = x.shape
    padded = np.pad(x.astype('int64')-zero, ((0,0),(1,1),(1,1),(0,0)))
    result = np.broadcast_to(bias.astype('int64'), (1,h,width,len(bias))).copy()
    for ry in range(3):
        for rx in range(3):
            result += np.einsum('bhwc,nc->bhwn', padded[:,ry:ry+h,rx:rx+width],
                w[:,ry,rx].astype('int64'), optimize=True)
    if np.max(np.abs(result)) > np.iinfo('int32').max:
        raise OverflowError('Reference overflows int32')
    return result.astype('int32')


def pack_numpy(w):
    co, _, _, ci = w.shape
    cp = (ci+7)//8*8
    padded = np.pad(w, ((0,0),(0,0),(0,0),(0,cp-ci)))
    return padded.reshape(co//4,4,3,3,cp//8,8).transpose(0,2,4,3,1,5).copy()


def remote_cmd(board, argv):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',board,
        shlex.join(list(map(str,argv)))], check=True, capture_output=True, text=True).stdout


@contextlib.contextmanager
def connection(board):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes',
        '-o','ConnectTimeout=10','-N','-L',f'127.0.0.1:{port}:127.0.0.1:9090',board],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        # rpc.connect retries only after the SSH local listener has started.
        for _ in range(30):
            if process.poll() is not None:
                raise RuntimeError(process.stderr.read().decode())
            try:
                session = rpc.connect('127.0.0.1',port,session_timeout=1800)
                break
            except Exception as exc:
                if not isinstance(exc, (ConnectionError, OSError)) and "Connect to" not in str(exc):
                    raise
                time.sleep(0.2)
        else:
            raise RuntimeError('SSH RPC forwarding did not become ready')
        yield session
    finally:
        process.terminate()
        process.wait(timeout=10)
        process.stderr.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board',required=True)
    parser.add_argument('--shape',default='8,8,64,64',help='H,W,Cin,Cout')
    parser.add_argument('--input-zero-point',type=int,default=-128)
    parser.add_argument('--output',type=Path,default=Path('artifacts/ime_slide/tvm-poc'))
    args = parser.parse_args()
    h, width, ci, co = map(int,args.shape.split(','))
    if min(h, width, ci, co) <= 0 or width % 4 or co % 4:
        raise ValueError('Positive dimensions required; width and output channels must be divisible by 4')
    if not -128 <= args.input_zero_point <= 127:
        raise ValueError('input zero point must fit int8')
    args.output.mkdir(parents=True,exist_ok=True)
    board_dir = remote_cmd(args.board,['mktemp','-d','/tmp/tvm-ime-slide-poc.XXXXXX']).strip()
    subprocess.run(['scp','-q',str(HERE/'ime_width3.c'),f'{args.board}:{board_dir}/'],check=True)
    remote_cmd(args.board,['gcc','-O3','-fPIC','-march=rv64gcv','-c',f'{board_dir}/ime_width3.c','-o',f'{board_dir}/helper.o'])
    helper = args.output/'helper.o'
    subprocess.run(['scp','-q',f'{args.board}:{board_dir}/helper.o',str(helper)],check=True)
    tgt = tvm.target.Target({'kind':'llvm','device':'riscv_cpu','mtriple':'riscv64-linux-gnu',
        'mcpu':'generic-rv64','mattr':['+m','+a','+f','+d','+c','+v','+zvl256b'],'mabi':'lp64d','num-cores':1})
    report = {'status':'running', 'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'shape_nhwc':[1,h,width,ci], 'output_channels':co,
        'input_zero_point':args.input_zero_point,'weight_zero_point':0,
        'tvm_version':tvm.__version__,'target':str(tgt),'full_im2col':False,
        'readable_activation_pixels':{'base':6,'slide':6,'guarded':8},'weight_prepacking':'TVM kernel or precomputed host equivalent',
        'helper_sha256':hashlib.sha256((HERE/'ime_width3.c').read_bytes()).hexdigest(),
        'variants':{}, 'math_threads':1, 'runtime_threads_control_math':False,
        'compiler_flags':['gcc','-O3','-fPIC','-march=rv64gcv'],
        'timing_scope':'complete Relax VM calls with allocation/dispatch/padding/unpacking and bias/zero-point correction; no requantization',
        'scope':'batch1, 3x3, stride1, SAME, signed int8, weight zero point 0, int32 output',
        'constant_weight_sums_precomputed':True}
    result_path=args.output/'results.json'
    result_path.write_text(json.dumps(report,indent=2)+'\n')
    with connection(args.board) as session:
        device = session.cpu(0)
        report['runtime_threads'] = session.get_function('runtime.NumThreads')()
        vms={}
        for kind in ('base','slide','guarded'):
            out=args.output/kind;out.mkdir(exist_ok=True)
            mod,sch=graph(h,width,ci,co,args.input_zero_point,kind)
            (out/'model.relax').write_text(mod.script())
            (out/'schedule.trace.py').write_text(str(sch.trace))
            (out/'schedule.trace.json').write_text(tvm.ir.save_json(sch.trace))
            executable=relax.build(mod,target=tgt)
            archive=out/'model.tar'
            executable.export_library(str(archive),addons=[str(helper.resolve())])
            name=f'ime_slide_poc_{kind}_{uuid.uuid4().hex}.tar'
            session.upload(bytearray(archive.read_bytes()),name)
            vms[kind]=relax.VirtualMachine(session.load_module(name),device)
            report['variants'][kind]={'tensorized':True,'checks':[],'timings':{}}
            print('Built and linked',kind,flush=True)
        rng=np.random.default_rng(42)
        for sample in range(4):
            x=rng.integers(-128,128,(1,h,width,ci),dtype='int8')
            w=rng.integers(-128,128,(co,3,3,ci),dtype='int8')
            bias=rng.integers(-100000,100001,co,dtype='int32')
            label=('random','extremes','zero_input','spatial_pattern')[sample]
            if sample==1:
                x=np.where(np.indices(x.shape).sum(0)%2,127,-128).astype('int8')
                w=np.where(np.indices(w.shape).sum(0)%2,-128,127).astype('int8')
            elif sample==2:
                x.fill(args.input_zero_point)
            elif sample==3:
                x=((np.indices(x.shape)*np.array([0,17,11,3])[:,None,None,None,None]).sum(0)%251-125).astype('int8')
            expected=reference(x,w,bias,args.input_zero_point)
            sums=w.astype('int32').sum(axis=(1,2,3)).astype('int32')
            inputs={name:[tvm.nd.array(v,device=device) for v in values] for name,values in {
                'main':(x,w,bias,sums),'run_prepacked':(x,pack_numpy(w),bias,sums)}.items()}
            for kind,vm in vms.items():
                for name,values in inputs.items():
                    for invocation in range(2):
                        vm.set_input(name,*values)
                        vm.invoke_stateful(name)
                        got=vm.get_outputs(name).numpy()
                        np.testing.assert_array_equal(got,expected)
                    report['variants'][kind]['checks'].append({'case':label,'entry':name,'exact':True,'invocations':2})
            print('Correct:',label,flush=True)
        # Alternating complete VM calls, with allocation/dispatch/padding/unpacking.
        for name,values in inputs.items():
            saved={}
            for kind,vm in vms.items():
                saved[kind]=f'bench_{kind}_{name}'
                vm.save_function(name,saved[kind],*values,include_return=False)
                report['variants'][kind]['timings'][name]=[]
            for round_index in range(3):
                for kind in (list(vms) if round_index%2==0 else list(reversed(vms))):
                    times=list(vms[kind].time_evaluator(saved[kind],device,number=5,repeat=5,min_repeat_ms=100)().results)
                    report['variants'][kind]['timings'][name].extend(times)
        report['speedups']={}
        for name in inputs:
            medians={k:float(np.median(v['timings'][name])) for k,v in report['variants'].items()}
            report['speedups'][name]={'baseline_seconds':medians['base'],'slide_seconds':medians['slide'],
                'speedup':medians['base']/medians['slide'],
                'guarded_slide_seconds':medians['guarded'], 'guarded_speedup':medians['base']/medians['guarded']}
        report['correct']=True
        report['status']='passed'
        report['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        (args.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report['speedups'],indent=2),flush=True)
        print('Results:',args.output/'results.json',flush=True)


if __name__=='__main__':
    main()
