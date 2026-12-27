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

"""Exact high-word rescaling from the constants of a fused TVM QNN task."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import te

from tvm.flex.dispatch import compiler as fc

from crt_fixtures import code, compiled, esp_assembly, extract
from qnn_fixtures import DOUBLE, dense_chain
from test_crt_qnn import choose, conv, crt, graph


@pytest.mark.parametrize("double", [False, True])
def test_high_word_all_shifts(double):
    """Include both signs, exact halves, near carry, shifts 1/21 and 2/31."""
    from tvm.flex.dispatch.compiler.requantize import high_word

    limit = (1 << 29) if double else (1 << 31)
    x = list(range(-259, 260)) + [-limit + int(double), limit - 1, 17141, -17141]
    m = [0, 1, 1 << 30, (1 << 30) + 1, 1459272817, (1 << 31) - 1]
    s = range(1, 22) if double else range(2, 32)
    data = np.array(np.meshgrid(x, m, s), dtype="int64").reshape(3, -1)
    x, m, s = data
    if double:
        high = (x * m + (1 << 30)) >> 31
        expected = np.sign(high) * ((np.abs(high) + (1 << (s - 1))) >> s)
    else:
        expected = (x * m + (1 << (s + 30))) >> (s + 31)
    args = [te.placeholder(x.shape, dtype="int32", name=name) for name in "xms"]
    out = te.compute(x.shape, lambda i: high_word(*(a[i] for a in args), double=double))
    func = tvm.build(te.create_prim_func(args + [out]), target="llvm")
    result = tvm.nd.empty(x.shape, "int32")
    func(*(tvm.nd.array(a.astype("int32")) for a in data), result)
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("one_scale,reverse", [(True, False), (False, True)])
def test_auto_and_reference_dense(tmp_path, one_scale, reverse):
    scales = None if one_scale else np.linspace(0.01, 0.3, 7, dtype="float32")
    mod, x, expected = dense_chain(one_scale=one_scale, reverse=reverse, scales=scales)
    impl = crt()
    auto = graph(tmp_path, mod, impl)
    task, mapping = choose(auto)
    assert task.options["q31"] == "double_mulhsu_v1"
    factory = fc.build_crt_candidate(auto, mapping)
    compiled(tmp_path, factory, x, expected, 2)
    assert "1073741824) >> (int64_t)31" not in code(tmp_path, factory)
    baseline = graph(tmp_path, mod, replace(impl, crt=replace(impl.crt, requantize="reference")))
    reference, mapping = choose(baseline)
    assert "q31" not in reference.options and reference.id != task.id
    original = fc.build_crt_candidate(baseline, mapping)
    compiled(tmp_path, original, x, expected, 2)
    assert "1073741824) >> (int64_t)31" in code(tmp_path, original)


@pytest.mark.parametrize("point", [-128, 0, 67])
def test_per_channel_conv(tmp_path, point):
    mod, x, expected = conv(3, 3, 1, (1, 1, 1, 1), -17, point=point)
    ex = graph(tmp_path, mod, crt())
    task, mapping = choose(ex)
    assert task.options["q31"] == "double_mulhsu_v1"
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)


@pytest.mark.parametrize("bias,scale", [(1 << 29, 0.125), (0, 0.75), (0, 2.0), (0, 2.0 ** -23)])
def test_guard_keeps_original(tmp_path, bias, scale):
    mod, x, expected = dense_chain(scales=np.float32(scale), bias_value=bias)
    ex = graph(tmp_path, mod, crt())
    task, mapping = choose(ex)
    assert "q31" not in task.options
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)


def test_one_unsupported_channel_keeps_reference(tmp_path):
    scales = np.full(7, 0.125, dtype="float32")
    scales[-1] = 2.0
    mod, x, expected = dense_chain(scales=scales)
    ex = graph(tmp_path, mod, crt())
    task, mapping = choose(ex)
    assert "q31" not in task.options
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)


def test_tighter_weight_proof(tmp_path):
    # K * 128**2 exceeds the remaining margin. The actual row sums fit.
    mod, x, expected = dense_chain(one_scale=True, bias_value=(1 << 29) - 40000)
    ex = graph(tmp_path, mod, crt())
    task, mapping = choose(ex)
    assert task.options["q31"] == "double_mulhsu_v1"
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)


def test_rv32_signed_unsigned_high_word(tmp_path):
    mod, _, _ = conv(3, 3, 1, (1, 1, 1, 1), -17)
    ex = graph(tmp_path, mod, crt())
    _, mapping = choose(ex)
    asm = esp_assembly(tmp_path, fc.build_crt_candidate(ex, mapping))
    assert "mulhsu" in asm


def test_single_rounding_preserved(tmp_path):
    mod, x, _ = dense_chain(scales=np.full(7, 0.125, dtype="float32"))
    impl = crt()
    ex = extract(
        tmp_path,
        mod,
        {"call0": [impl]},
        pass_config={**DOUBLE, "tir.tflite_double_rounding": False},
    )
    task, mapping = choose(ex)
    assert task.options["q31"] == "single_mulh_v1"
    link = next(l for l in ex.links if l.task == task.id)
    _, w, bias, *_ = ex.constant_inputs(link)
    acc = x.astype("int64") @ w[:, :3].T.astype("int64") + bias
    expected = np.clip(((acc + 4) >> 3) - 5, -128, 127).astype("int8")
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)


def test_stale_rescale_mode(tmp_path):
    from tvm.flex.dispatch.compiler.crt_lower import lower

    ex = graph(tmp_path, dense_chain(one_scale=True)[0], crt())
    task, _ = choose(ex)
    stale = replace(task, options={**task.options, "q31": "single_mulh_v1"})
    with pytest.raises(ValueError, match="requantization"):
        lower(ex, stale, ex.tasks[task.id].dispatched[0])
