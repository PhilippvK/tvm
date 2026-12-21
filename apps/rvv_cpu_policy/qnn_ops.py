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
"""Integer residual ADD/global average pool, plus an explicitly FP32 SOFTMAX."""
import numpy as np
from tvm import te, tir
from qnn_conv import quantized_multiplier


def qmul(value, multiplier, shift):
    value = value.astype('int64') * (1 << max(shift, 0))
    product = value * int(multiplier)
    nudge = tir.if_then_else(product >= 0, tir.const(1 << 30, 'int64'), tir.const(1 - (1 << 30), 'int64'))
    high = tir.truncdiv(product + nudge, tir.const(1 << 31, 'int64'))
    right = max(-shift, 0)
    mask = (1 << right) - 1
    threshold = (mask >> 1) + tir.if_then_else(high < 0, tir.const(1, 'int64'), tir.const(0, 'int64'))
    return (high >> right) + tir.if_then_else((high & mask) > threshold, tir.const(1, 'int64'), tir.const(0, 'int64'))


def qm(real):
    m, shift = quantized_multiplier(np.array([real]))
    return int(m[0]), int(shift[0])


def activation_bounds(op):
    quant = op['outputs'][0]['quantization']
    low, high = -128, 127
    kind = op.get('fused_activation', 0)
    if kind in (1, 3):
        low = max(low, quant['zero_point'][0])
    if kind == 3:
        high = min(high, int(np.floor(6 / quant['scale'][0] + 0.5)) + quant['zero_point'][0])
    assert kind in (0, 1, 3)
    return low, high


def add(op):
    shape = tuple(op['outputs'][0]['shape'])
    a = te.placeholder(shape, 'int8', name='A')
    b = te.placeholder(shape, 'int8', name='B')
    qa, qb = [x['quantization'] for x in op['inputs']]
    qo = op['outputs'][0]['quantization']
    twice_max = 2 * max(qa['scale'][0], qb['scale'][0])
    ma, sa = qm(qa['scale'][0] / twice_max)
    mb, sb = qm(qb['scale'][0] / twice_max)
    mo, so = qm(twice_max / ((1 << 20) * qo['scale'][0]))
    low, high = activation_bounds(op)
    # Keep fixed-point stages explicit. Nesting all three qmul expressions in
    # one expression causes pathological simplification in TVM's loop passes.
    va = te.compute(shape, lambda *ix: qmul(
        (a[ix].astype('int32') - qa['zero_point'][0]) * (1 << 20), ma, sa).astype('int32'), name='add_rescale_a')
    vb = te.compute(shape, lambda *ix: qmul(
        (b[ix].astype('int32') - qb['zero_point'][0]) * (1 << 20), mb, sb).astype('int32'), name='add_rescale_b')
    summed = te.compute(shape, lambda *ix: va[ix] + vb[ix], name='add_sum')
    def body(*indices):
        value = qmul(summed[indices], mo, so) + qo['zero_point'][0]
        return tir.min(tir.max(value, low), high).astype('int8')
    out = te.compute(shape, body, name='qnn_add')
    return te.create_prim_func([a, b, out])


def average_pool(op):
    shape = tuple(op['inputs'][0]['shape'])
    assert op['outputs'][0]['shape'][1:3] == [1, 1]
    assert op['kernel'] == list(shape[1:3])
    assert op['inputs'][0]['quantization'] == op['outputs'][0]['quantization']
    a = te.placeholder(shape, 'int8', name='A')
    rh = te.reduce_axis((0, shape[1]), 'rh')
    rw = te.reduce_axis((0, shape[2]), 'rw')
    sums = te.compute((shape[0], shape[3]), lambda b, c: te.sum(a[b, rh, rw, c].astype('int32'), axis=[rh, rw]), name='pool_sum')
    count = shape[1] * shape[2]
    low, high = activation_bounds(op)
    def body(b, h, w, c):
        total = sums[b, c]
        rounded = tir.truncdiv(total + tir.if_then_else(total > 0, count // 2, -(count // 2)), count)
        return tir.min(tir.max(rounded, low), high).astype('int8')
    out = te.compute(tuple(op['outputs'][0]['shape']), body, name='qnn_average_pool')
    return te.create_prim_func([a, out])


def softmax(op):
    shape = tuple(op['inputs'][0]['shape'])
    assert len(shape) == 2
    a = te.placeholder(shape, 'int8', name='A')
    qin, qout = op['inputs'][0]['quantization'], op['outputs'][0]['quantization']
    rmax = te.reduce_axis((0, shape[1]), 'rmax')
    maxima = te.compute((shape[0],), lambda i: te.max(a[i, rmax].astype('int32'), axis=rmax), name='softmax_max')
    exps = te.compute(shape, lambda i, j: tir.exp((a[i, j].astype('int32') - maxima[i]).astype('float32') *
        tir.const(qin['scale'][0] * op['beta'], 'float32')), name='softmax_exp_fp32')
    rsum = te.reduce_axis((0, shape[1]), 'rsum')
    totals = te.compute((shape[0],), lambda i: te.sum(exps[i, rsum], axis=rsum), name='softmax_sum')
    def body(i, j):
        value = tir.floor(exps[i, j] / totals[i] / tir.const(qout['scale'][0], 'float32') + 0.5).astype('int32') + qout['zero_point'][0]
        return tir.min(tir.max(value, -128), 127).astype('int8')
    out = te.compute(shape, body, name='softmax_output_int8')
    return te.create_prim_func([a, out])


def fc_requant(layer, rows, columns):
    """Match LiteRT 2.4.1 BUILTIN_REF's FP64 scaling and round-away-from-zero.

    Source: google-ai-edge/LiteRT v2.4.1,
    tflite/kernels/internal/reference/integer_ops/fully_connected.h.
    Integer optimized kernels use a different fixed-point rounding path.
    """
    iq, wq = [x['quantization'] for x in layer['inputs'][:2]]
    oq = layer['outputs'][0]['quantization']
    assert len(wq['scale']) == 1, 'This model uses per-tensor FC scales'
    scale = float(iq['scale'][0]) * float(wq['scale'][0]) / float(oq['scale'][0])
    acc = te.placeholder((rows, columns), 'int32', name='accumulator')
    bias = te.placeholder((columns,), 'int32', name='bias')
    low, high = activation_bounds(layer)
    def body(i, j):
        value = (acc[i, j] + bias[j]).astype('float64') * tir.const(scale, 'float64')
        rounded = tir.if_then_else(value >= 0, tir.floor(value + tir.const(0.5, 'float64')),
            tir.ceil(value - tir.const(0.5, 'float64'))).astype('int32') + oq['zero_point'][0]
        return tir.min(tir.max(rounded, low), high).astype('int8')
    out = te.compute((rows, columns), body, name='fc_reference_requant_fp64')
    return te.create_prim_func([acc, bias, out])
