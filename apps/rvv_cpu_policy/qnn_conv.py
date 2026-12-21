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
"""True integer ResNet8 Conv2D via uint8 im2col, int8 GEMM, and Q31 requantization.

This explicit im2col lowering is an extension experiment, not part of PR18243.
Both its packing and requantization costs must be included in layer/model timings.
"""
import json
from pathlib import Path

import numpy as np
import tvm
from tvm import te, tir
from benchmark_dense import workload


def quantized_multiplier(real):
    fraction, exponent = np.frexp(np.asarray(real, dtype='float64'))
    multiplier = np.floor(fraction * (1 << 31) + 0.5).astype('int64')
    adjust = multiplier == (1 << 31)
    multiplier[adjust] //= 2
    exponent = exponent.astype('int32') + adjust.astype('int32')
    if np.any(exponent < -31):
        raise ValueError('Very small multipliers need TFLite underflow handling')
    return multiplier.astype('int32'), exponent


def requantize_numpy(accumulator, multipliers, shifts, output_zero_point, bounds):
    value = accumulator.astype('int64')
    left, right = np.maximum(shifts, 0), np.maximum(-shifts, 0)
    value = value * np.left_shift(np.int64(1), left)
    if np.any(value < -(1 << 31)) or np.any(value > (1 << 31) - 1):
        raise OverflowError('Q31 input exceeds int32')
    product = value * multipliers.astype('int64')
    nudge = np.where(product >= 0, 1 << 30, 1 - (1 << 30))
    numerator = product + nudge
    # Truncate toward zero without a lossy float conversion.
    high = np.where(numerator >= 0, numerator // (1 << 31), -((-numerator) // (1 << 31)))
    mask = np.left_shift(np.int64(1), right) - 1
    threshold = (mask >> 1) + (high < 0)
    rounded = (high >> right) + ((high & mask) > threshold)
    return np.clip(rounded + output_zero_point, *bounds).astype('int8')


def layer_parameters(layer, directory):
    assert layer['inputs'][0]['dtype'] == 'INT8' and layer['outputs'][0]['dtype'] == 'INT8'
    iq = layer['inputs'][0]['quantization']
    wq = layer['inputs'][1]['quantization']
    oq = layer['outputs'][0]['quantization']
    # The exact selected model satisfies these properties for all nine convolutions.
    assert iq['zero_point'] == [-128]
    assert set(wq['zero_point']) == {0}
    constants = np.load(Path(directory) / layer['constants'])
    scale = np.asarray(wq['scale']) * iq['scale'][0] / oq['scale'][0]
    multipliers, shifts = quantized_multiplier(scale)
    channels = constants['weights'].shape[0]
    multipliers = np.broadcast_to(multipliers, (channels,)).copy()
    shifts = np.broadcast_to(shifts, (channels,)).copy()
    zero = oq['zero_point'][0]
    bounds = [-128, 127]
    # TFLite activation enum: NONE=0, RELU=1, RELU_N1_TO_1=2, RELU6=3.
    activation = layer['fused_activation']
    if activation == 1:
        bounds[0] = max(-128, zero)
    elif activation == 3:
        bounds[0] = max(-128, zero)
        bounds[1] = min(127, int(np.floor(6 / oq['scale'][0] + 0.5)) + zero)
    elif activation != 0:
        raise NotImplementedError(f'Activation {activation}')
    return constants['weights'], constants['bias'], multipliers, shifts, zero, bounds


def primitive_functions(layer):
    batch, height, width, channels = layer['inputs'][0]['shape']
    outputs, kh, kw, _ = layer['inputs'][1]['shape']
    _, oh, ow, _ = layer['outputs'][0]['shape']
    sh, sw = layer['stride']
    dh, dw = layer['dilation']
    top = max((oh - 1) * sh + (kh - 1) * dh + 1 - height, 0) // 2 if layer['padding'] == 'SAME' else 0
    left = max((ow - 1) * sw + (kw - 1) * dw + 1 - width, 0) // 2 if layer['padding'] == 'SAME' else 0
    m, n, k = batch * oh * ow, outputs, kh * kw * channels
    a = te.placeholder((batch, height, width, channels), 'int8', name='input')
    def pack(row, reduction):
        b = row // (oh * ow)
        h = (row // ow % oh) * sh + (reduction // (kw * channels)) * dh - top
        w = (row % ow) * sw + (reduction // channels % kw) * dw - left
        c = reduction % channels
        return tir.if_then_else(tir.all(h >= 0, h < height, w >= 0, w < width),
            (a[b, h, w, c].astype('int32') + 128).astype('uint8'), tir.const(0, 'uint8'))
    packed = te.compute((m, k), pack, name='im2col')
    packing = te.create_prim_func([a, packed])
    dense = workload((m, n, k), ('uint8', 'int8', 'int32'))
    acc = te.placeholder((m, n), 'int32', name='accumulator')
    bias = te.placeholder((n,), 'int32', name='bias')
    mult = te.placeholder((n,), 'int32', name='multiplier')
    shift = te.placeholder((n,), 'int32', name='shift')
    # Constants are supplied by layer_parameters; embed only activation limits/zero point.
    oq = layer['outputs'][0]['quantization']
    zero = oq['zero_point'][0]
    low, high = -128, 127
    if layer['fused_activation'] in (1, 3):
        low = max(low, zero)
    if layer['fused_activation'] == 3:
        high = min(high, int(np.floor(6 / oq['scale'][0] + 0.5)) + zero)
    assert layer['fused_activation'] in (0, 1, 3)
    def post(row, col):
        value = (acc[row, col] + bias[col]).astype('int64')
        value = value * (tir.const(1, 'int64') << tir.max(shift[col], 0))
        product = value * mult[col].astype('int64')
        nudge = tir.if_then_else(product >= 0, tir.const(1 << 30, 'int64'), tir.const(1 - (1 << 30), 'int64'))
        highmul = tir.truncdiv(product + nudge, tir.const(1 << 31, 'int64'))
        right = tir.max(-shift[col], 0)
        mask = (tir.const(1, 'int64') << right) - 1
        threshold = (mask >> 1) + tir.if_then_else(highmul < 0, tir.const(1, 'int64'), tir.const(0, 'int64'))
        rounded = (highmul >> right) + tir.if_then_else((highmul & mask) > threshold,
            tir.const(1, 'int64'), tir.const(0, 'int64'))
        return tir.min(tir.max(rounded + zero, low), high).astype('int8')
    output = te.compute((m, n), post, name='requantize')
    requant = te.create_prim_func([acc, bias, mult, shift, output])
    return packing, dense, requant


def reference_convolution(x, weights, layer):
    batch, height, width, channels = x.shape
    _, oh, ow, outputs = layer['outputs'][0]['shape']
    _, kh, kw, _ = weights.shape
    sh, sw = layer['stride']
    dh, dw = layer['dilation']
    pad_h = max((oh - 1) * sh + (kh - 1) * dh + 1 - height, 0) if layer['padding'] == 'SAME' else 0
    pad_w = max((ow - 1) * sw + (kw - 1) * dw + 1 - width, 0) if layer['padding'] == 'SAME' else 0
    # Independent spatial convolution: no reuse of the generated im2col indexing.
    centered = np.pad(x.astype('int64') + 128,
        ((0, 0), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2), (0, 0)))
    result = np.zeros((batch, oh, ow, outputs), dtype='int64')
    for h in range(kh):
        for w in range(kw):
            tile = centered[:, h * dh:h * dh + oh * sh:sh, w * dw:w * dw + ow * sw:sw, :]
            result += np.tensordot(tile, weights[:, h, w, :].astype('int64'), axes=([-1], [-1]))
    return result


def validate_local(directory):
    model = json.loads((Path(directory) / 'model.json').read_text())
    rng = np.random.default_rng(42)
    results = []
    for layer in model['operators']:
        if layer['kind'] != 'CONV_2D':
            continue
        weights, bias, mult, shift, zero, bounds = layer_parameters(layer, directory)
        funcs = primitive_functions(layer)
        modules = [tvm.build(f, target='llvm') for f in funcs]
        x = rng.integers(-128, 128, layer['inputs'][0]['shape'], dtype='int8')
        ref = reference_convolution(x, weights, layer)
        shape = (ref.shape[0] * ref.shape[1] * ref.shape[2], ref.shape[3])
        k = int(np.prod(weights.shape[1:]))
        packed = tvm.nd.empty((shape[0], k), 'uint8')
        acc = tvm.nd.empty(shape, 'int32')
        output = tvm.nd.empty(shape, 'int8')
        modules[0](tvm.nd.array(x), packed)
        modules[1](packed, tvm.nd.array(weights.reshape(shape[1], k)), acc)
        np.testing.assert_array_equal(acc.numpy().reshape(ref.shape), ref)
        modules[2](acc, tvm.nd.array(bias), tvm.nd.array(mult), tvm.nd.array(shift), output)
        quantized = requantize_numpy(ref + bias, mult, shift, zero, bounds)
        np.testing.assert_array_equal(output.numpy().reshape(ref.shape), quantized)
        oracle_checks = []
        for sample in sorted(Path(directory).glob('sample*.npz')):
            data = np.load(sample)
            real_input = data[f"tensor_{layer['inputs'][0]['index']}"]
            real_expected = data[f"tensor_{layer['outputs'][0]['index']}"]
            modules[0](tvm.nd.array(real_input), packed)
            modules[1](packed, tvm.nd.array(weights.reshape(shape[1], k)), acc)
            modules[2](acc, tvm.nd.array(bias), tvm.nd.array(mult), tvm.nd.array(shift), output)
            got = output.numpy().reshape(real_expected.shape)
            delta = np.abs(got.astype('int32') - real_expected.astype('int32'))
            oracle_checks.append({'sample': sample.name, 'exact': bool(np.all(delta == 0)),
                'max_abs_error_lsb': int(delta.max()), 'mismatches': int(np.count_nonzero(delta))})
        results.append({'operator_index': layer['operator_index_0based'],
            'conv_number': layer['conv_number_1based'], 'accumulator_exact': True,
            'requantization_matches_numpy': True, 'tflite_oracle_checked': bool(oracle_checks),
            'tflite_checks': oracle_checks})
    (Path(directory) / 'local_integer_checks.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
    if any(not c['exact'] for r in results for c in r['tflite_checks']):
        raise AssertionError('TFLite bit-exactness gate failed; inspect local_integer_checks.json')


if __name__ == '__main__':
    HERE = Path(__file__).resolve().parent
    validate_local(HERE / 'reference/resnet8')
