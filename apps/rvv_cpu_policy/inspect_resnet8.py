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
"""Inventory the exact MLPerf Tiny TFLite model and export Conv2D parameters."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'sources/flatbuffers/python'), str(HERE / 'sources/tflite-schema')]
import tflite

TYPES = {value: name for name, value in vars(tflite.TensorType).items() if isinstance(value, int)}
OPS = {value: name for name, value in vars(tflite.BuiltinOperator).items() if isinstance(value, int)}
NUMPY_TYPES = {tflite.TensorType.INT8: 'int8', tflite.TensorType.UINT8: 'uint8',
               tflite.TensorType.INT32: 'int32', tflite.TensorType.FLOAT32: 'float32'}


def describe(tensor, index):
    quant = tensor.Quantization()
    return {'index': int(index), 'name': tensor.Name().decode(),
        'shape': tensor.ShapeAsNumpy().tolist(), 'dtype': TYPES[tensor.Type()],
        'buffer': tensor.Buffer(), 'quantization': None if quant is None else {
            'scale': [quant.Scale(i) for i in range(quant.ScaleLength())],
            'zero_point': [quant.ZeroPoint(i) for i in range(quant.ZeroPointLength())],
            'axis': quant.QuantizedDimension()}}


def inventory(path, output):
    data = path.read_bytes()
    model = tflite.Model.GetRootAsModel(data, 0)
    graph = model.Subgraphs(0)
    result = {'source': 'https://github.com/mlcommons/tiny/blob/master/benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite',
        'sha256': hashlib.sha256(data).hexdigest(),
        'inputs': [describe(graph.Tensors(graph.Inputs(i)), graph.Inputs(i)) for i in range(graph.InputsLength())],
        'outputs': [describe(graph.Tensors(graph.Outputs(i)), graph.Outputs(i)) for i in range(graph.OutputsLength())],
        'operators': []}
    output.mkdir(parents=True, exist_ok=True)
    conv_count = 0
    for index in range(graph.OperatorsLength()):
        op = graph.Operators(index)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        entry = {'operator_index_0based': index, 'operator_number_1based': index + 1,
            'kind': OPS.get(code, str(code)),
            'inputs': [describe(graph.Tensors(op.Inputs(i)), op.Inputs(i)) for i in range(op.InputsLength()) if op.Inputs(i) >= 0],
            'outputs': [describe(graph.Tensors(op.Outputs(i)), op.Outputs(i)) for i in range(op.OutputsLength())]}
        if code == tflite.BuiltinOperator.CONV_2D:
            conv_count += 1
            options = tflite.Conv2DOptions()
            table = op.BuiltinOptions()
            options.Init(table.Bytes, table.Pos)
            entry.update(conv_number_1based=conv_count, stride=[options.StrideH(), options.StrideW()],
                dilation=[options.DilationHFactor(), options.DilationWFactor()],
                padding='SAME' if options.Padding() == tflite.Padding.SAME else 'VALID',
                fused_activation=options.FusedActivationFunction())
            arrays = {}
            for i, label in ((1, 'weights'), (2, 'bias')):
                tensor = graph.Tensors(op.Inputs(i))
                buffer = model.Buffers(tensor.Buffer()).DataAsNumpy()
                arrays[label] = np.frombuffer(buffer, dtype=NUMPY_TYPES[tensor.Type()]).reshape(tensor.ShapeAsNumpy())
            name = f'conv{conv_count:02d}_op{index:02d}.npz'
            np.savez(output / name, **arrays)
            entry['constants'] = name
        elif code == tflite.BuiltinOperator.FULLY_CONNECTED:
            options = tflite.FullyConnectedOptions()
            table = op.BuiltinOptions()
            options.Init(table.Bytes, table.Pos)
            entry['fused_activation'] = options.FusedActivationFunction()
            arrays = {}
            for i, label in ((1, 'weights'), (2, 'bias')):
                tensor = graph.Tensors(op.Inputs(i))
                arrays[label] = np.frombuffer(model.Buffers(tensor.Buffer()).DataAsNumpy(),
                    dtype=NUMPY_TYPES[tensor.Type()]).reshape(tensor.ShapeAsNumpy())
            name = f'fc_op{index:02d}.npz'
            np.savez(output / name, **arrays)
            entry['constants'] = name
        elif code == tflite.BuiltinOperator.ADD:
            options = tflite.AddOptions()
            table = op.BuiltinOptions()
            options.Init(table.Bytes, table.Pos)
            entry['fused_activation'] = options.FusedActivationFunction()
        elif code == tflite.BuiltinOperator.AVERAGE_POOL_2D:
            options = tflite.Pool2DOptions()
            table = op.BuiltinOptions()
            options.Init(table.Bytes, table.Pos)
            entry.update(kernel=[options.FilterHeight(), options.FilterWidth()],
                stride=[options.StrideH(), options.StrideW()],
                padding='SAME' if options.Padding() == tflite.Padding.SAME else 'VALID',
                fused_activation=options.FusedActivationFunction())
        elif code == tflite.BuiltinOperator.SOFTMAX:
            options = tflite.SoftmaxOptions()
            table = op.BuiltinOptions()
            options.Init(table.Bytes, table.Pos)
            entry['beta'] = options.Beta()
        result['operators'].append(entry)
    result['source_commits'] = {name: subprocess.check_output(
        ['git', '-C', str(HERE / 'sources' / name), 'rev-parse', 'HEAD'], text=True).strip()
        for name in ('mlcommons-tiny', 'flatbuffers', 'tflite-schema')
        if (HERE / 'sources' / name / '.git').exists()}
    (output / 'model.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Model SHA256:', result['sha256'])
    for op in result['operators']:
        print(op['operator_index_0based'], op['kind'], 'conv#' + str(op.get('conv_number_1based', '-')),
            [x['shape'] for x in op['inputs']], '->', [x['shape'] for x in op['outputs']])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=HERE / 'sources/mlcommons-tiny/benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite')
    parser.add_argument('--output', type=Path, default=HERE / 'reference/resnet8')
    args = parser.parse_args()
    inventory(args.model, args.output)
