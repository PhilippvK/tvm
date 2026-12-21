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
"""Build actual MLPerf Tiny ResNet8 weights into a VM graph of integer kernels.

Convolutions use explicit im2col + GEMM + integer requantization. This extension
must be distinguished from the dense-only PR. The last softmax uses FP32 math;
FC requantization uses LiteRT reference FP64 math. Convolution/FC accumulation,
convolution requantization, residual ADD, and pooling are integer.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import tvm
from tvm import relax
from benchmark_dense import target
HERE = Path(__file__).resolve().parent
from qnn_conv import layer_parameters, primitive_functions
import qnn_ops


def fc_as_conv(layer):
    conv = copy.deepcopy(layer)
    batch, channels = layer['inputs'][0]['shape']
    outputs = layer['outputs'][0]['shape'][1]
    conv['inputs'][0]['shape'] = [batch, 1, 1, channels]
    conv['inputs'][1]['shape'] = [outputs, 1, 1, channels]
    conv['outputs'][0]['shape'] = [batch, 1, 1, outputs]
    conv.update(stride=[1, 1], dilation=[1, 1], padding='VALID')
    return conv


def build_graph(model, directory, scheduled=None):
    """scheduled maps operator index to a tuned GEMM PrimFunc; absent => untuned."""
    scheduled = scheduled or {}
    bb = relax.BlockBuilder()
    layers = {}
    for layer in model['operators']:
        idx = layer['operator_index_0based']
        name = f'layer{idx:02d}'
        kind = layer['kind']
        # RESHAPE's second TFLite input is a constant shape, not an activation.
        inputs = layer['inputs'][:1] if kind in ('RESHAPE', 'FULLY_CONNECTED', 'CONV_2D') else layer['inputs']
        variables = [relax.Var(f'input{i}', relax.TensorStructInfo(x['shape'], x['dtype'].lower())) for i, x in enumerate(inputs)]
        gv_list = []
        if kind in ('CONV_2D', 'FULLY_CONNECTED'):
            conv = fc_as_conv(layer) if kind == 'FULLY_CONNECTED' else layer
            pack, dense, post = primitive_functions(conv)
            if kind == 'FULLY_CONNECTED':
                post = qnn_ops.fc_requant(layer, conv['outputs'][0]['shape'][0],
                    conv['outputs'][0]['shape'][3])
            if idx in scheduled:
                dense = scheduled[idx]
            for suffix, func in (('pack', pack), ('gemm', dense), ('requant', post)):
                gv_list.append(bb.add_func(func.with_attr('global_symbol', f'{name}_{suffix}').with_attr('tir.is_scheduled', True), f'{name}_{suffix}'))
            weights, bias, mult, shift, _, _ = layer_parameters(conv, directory)
        elif kind != 'RESHAPE':
            func = {'ADD': qnn_ops.add, 'AVERAGE_POOL_2D': qnn_ops.average_pool, 'SOFTMAX': qnn_ops.softmax}[kind](layer)
            gv_list.append(bb.add_func(func.with_attr('global_symbol', name + '_kernel').with_attr('tir.is_scheduled', True), name + '_kernel'))
        with bb.function(name, variables):
            with bb.dataflow():
                if kind in ('CONV_2D', 'FULLY_CONNECTED'):
                    shape = conv['inputs'][0]['shape']
                    a = variables[0]
                    if kind == 'FULLY_CONNECTED':
                        a = bb.emit(relax.op.reshape(a, shape))
                    m = int(np.prod(conv['outputs'][0]['shape'][:3]))
                    n = conv['outputs'][0]['shape'][3]
                    k = int(np.prod(conv['inputs'][1]['shape'][1:]))
                    packed = bb.emit(relax.call_tir(gv_list[0], [a], relax.TensorStructInfo((m, k), 'uint8')))
                    acc = bb.emit(relax.call_tir(gv_list[1], [packed, relax.const(weights.reshape(n, k))], relax.TensorStructInfo((m, n), 'int32')))
                    post_args = [acc, relax.const(bias)]
                    if kind == 'CONV_2D':
                        post_args += [relax.const(mult), relax.const(shift)]
                    value = bb.emit(relax.call_tir(gv_list[2], post_args, relax.TensorStructInfo((m, n), 'int8')))
                    value = bb.emit(relax.op.reshape(value, layer['outputs'][0]['shape']))
                elif kind == 'RESHAPE':
                    value = bb.emit(relax.op.reshape(variables[0], layer['outputs'][0]['shape']))
                else:
                    value = bb.emit(relax.call_tir(gv_list[0], variables, relax.TensorStructInfo(layer['outputs'][0]['shape'], 'int8')))
                result = bb.emit_output(value)
            bb.emit_func_output(result)
        layers[idx] = bb.get().get_global_var(name)
    for debug in (False, True):
        info = model['inputs'][0]
        x = relax.Var('input', relax.TensorStructInfo(info['shape'], info['dtype'].lower()))
        with bb.function('main_debug' if debug else 'main', [x]):
            with bb.dataflow():
                tensors = {info['index']: x}
                intermediate = []
                for layer in model['operators']:
                    idx = layer['operator_index_0based']
                    activation_inputs = layer['inputs'][:1] if layer['kind'] in ('RESHAPE', 'CONV_2D', 'FULLY_CONNECTED') else layer['inputs']
                    value = bb.emit(relax.Call(layers[idx], [tensors[t['index']] for t in activation_inputs]))
                    tensors[layer['outputs'][0]['index']] = value
                    intermediate.append(value)
                output = bb.emit_output(relax.Tuple(intermediate) if debug else value)
            bb.emit_func_output(output)
    return bb.get()


def compile_model(graph, tgt):
    # The explicit call_tir graph already contains scheduled kernels; preserve it
    # rather than silently replacing them with a different default schedule.
    return relax.build(graph, target=tgt)


def validate_vm(vm, device, model, directory):
    oracle = json.loads((Path(directory) / 'oracle.json').read_text())
    if oracle['model_sha256'] != model['sha256']:
        raise ValueError('Oracle/model SHA256 mismatch')
    for sample in oracle['samples']:
        path = Path(directory) / sample['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != sample['sha256']:
            raise ValueError(f'Oracle sample digest mismatch: {path}')
    rows = []
    for entry in oracle['samples']:
        sample = Path(directory) / entry['path']
        data = np.load(sample)
        x = tvm.nd.array(data[f"tensor_{model['inputs'][0]['index']}"], device=device)
        vm.set_input('main_debug', x)
        vm.invoke_stateful('main_debug')
        actual = vm.get_outputs('main_debug')
        if len(actual) != len(model['operators']):
            raise AssertionError('Missing operator-boundary outputs')
        for layer, got in zip(model['operators'], actual):
            expected = data[f"tensor_{layer['outputs'][0]['index']}"]
            delta = np.abs(got.numpy().astype('int32') - expected.astype('int32'))
            rows.append({'sample': sample.name, 'operator_index': layer['operator_index_0based'],
                'kind': layer['kind'], 'exact': bool(np.all(delta == 0)),
                'max_abs_error_lsb': int(delta.max()), 'mismatches': int(np.count_nonzero(delta))})
        expected = data[f"tensor_{model['outputs'][0]['index']}"]
        vm.set_input('main', x)
        vm.invoke_stateful('main')
        final = vm.get_outputs('main').numpy()
        rows.append({'sample': sample.name, 'kind': 'end_to_end',
            'exact': bool(np.array_equal(final, expected)),
            'max_abs_error_lsb': int(np.max(np.abs(final.astype('int32') - expected.astype('int32'))))})
    if not rows:
        raise RuntimeError('No TFLite reference samples found')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=['host', 'riscv'], default='host')
    parser.add_argument('--output', type=Path, default=Path('artifacts/pr18243/resnet8-untuned'))
    parser.add_argument('--references', type=Path, default=HERE / 'reference/resnet8')
    args = parser.parse_args()
    directory = args.references
    model = json.loads((directory / 'model.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    graph = build_graph(model, directory)
    (args.output / 'model.relax').write_text(graph.script())
    tgt = tvm.target.Target({'kind': 'llvm', 'num-cores': 1}) if args.target == 'host' else target(8)
    executable = compile_model(graph, tgt)
    executable.export_library(str(args.output / 'model.tar'))
    if args.target == 'host':
        vm = relax.VirtualMachine(executable, tvm.cpu())
        rows = validate_vm(vm, tvm.cpu(), model, directory)
        (args.output / 'correctness.json').write_text(json.dumps(rows, indent=2) + '\n')
        bad = [row for row in rows if not row['exact']]
        print(json.dumps({'checks': len(rows), 'failed': bad}, indent=2))
        if bad:
            raise AssertionError('ResNet8 graph differs from TFLite; see correctness.json')


if __name__ == '__main__':
    main()
