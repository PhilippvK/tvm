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

"""An untuned FLEX baseline must never inherit an optimized CPU strategy."""

import numpy as np
import pytest
import tvm
from tvm import relay, te
from tvm.relay.backend.te_compiler import get_valid_implementations, select_implementation
from tvm.target import Target


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_native_identity_schedule(kind):
    """SimplifyExpr may leave a primitive whose output is just its input."""
    data = te.placeholder((1, 8, 8, 16), dtype="int8")
    copy = te.compute(data.shape, lambda *i: data[i], name="identity", tag="injective")
    schedule = tvm.target.get_native_generic_func("schedule_injective")
    with Target(f"{kind} -device=flex_cpu -profile=host_scalar"):
        mod = tvm.lower(schedule([copy]), [data, copy])
    assert "T.parallel(" not in mod.script()
    assert "T.vectorized(" not in mod.script()


def args(expr):
    body = relay.transform.InferType()(tvm.IRModule.from_expr(expr))["main"].body
    inputs = [
        te.placeholder(a.checked_type.shape, dtype=a.checked_type.dtype, name=f"arg{i}")
        for i, a in enumerate(body.args)
    ]
    return body.op, body.attrs, inputs, body.checked_type


def check(expr, target, expected):
    op, attrs, inputs, ty = args(expr)
    assert op.get_attr("FTVMStrategy").has_specialization("flex_cpu")
    with target:
        impls = get_valid_implementations(op, attrs, inputs, ty, target)
        assert [i.name for i in impls] == [expected + ".flex_cpu"]
        impl, outs = select_implementation(op, attrs, inputs, ty, target)
        assert impl.name == impls[0].name
        schedule = impl.schedule(attrs, outs, target)
        mod = tvm.lower(schedule, inputs + list(outs), name="scalar")
    script = mod.script()
    for forbidden in (
        "T.parallel(",
        "T.vectorized(",
        "T.unroll(",
        "T.unrolled(",
        "T.thread_binding(",
        "contrib_dense_pack",
        "NCHWc",
        "auto_scheduler",
        "pragma_import",
        "tensorize",
    ):
        assert forbidden not in script
    assert list(outs[0].shape) == list(ty.shape) and outs[0].dtype == ty.dtype
    return mod


@pytest.mark.parametrize(
    "spec",
    [
        "llvm -device=flex_cpu -profile=host_scalar",
        "c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp",
        "llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=ime1,rvv",
    ],
)
def test_direct_strategies(spec, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected AutoTVM workload query")

    monkeypatch.setattr(tvm.autotvm.task, "get_workload", forbidden)
    t = Target(spec)
    x = relay.var("data", shape=(2, 8), dtype="int8")
    w = relay.var("w", shape=(3, 8), dtype="int8")
    check(relay.nn.dense(x, w, out_dtype="int32"), t, "dense")
    image = relay.var("image", shape=(1, 3, 7, 9), dtype="int8")
    for groups, kernel, channels, op in [
        (1, (4, 3, 3, 2), 4, "conv2d"),
        (1, (4, 3, 1, 1), 4, "pointwise_conv2d"),
        (3, (6, 1, 3, 3), 6, "depthwise_conv2d"),
    ]:
        weight = relay.var("weight", shape=kernel, dtype="int8")
        check(
            relay.nn.conv2d(image, weight, groups=groups, channels=channels, out_dtype="int32"),
            t,
            op,
        )
    x = relay.var("x", shape=(1, 4, 7, 7))
    w = relay.var("weight", shape=(8, 2, 3, 3))
    check(relay.nn.conv2d(x, w, groups=2, channels=8, padding=(0, 1, 2, 1)), t, "grouped_conv2d")


def test_elementwise_reduction_and_pool():
    t = Target("llvm -device=flex_cpu")
    x = relay.var("x", shape=(1, 4, 7, 7))
    b = relay.var("b", shape=(4,))
    for expr, kind in [
        (relay.add(x, x), "injective"),
        (relay.reshape(x, (1, -1)), "injective"),
        (relay.nn.relu(x), "injective"),
        (relay.nn.bias_add(x, b), "injective"),
        (relay.clip(x, 0, 6), "injective"),
        (relay.cast(x, "int32"), "injective"),
        (relay.sum(x, axis=(2, 3)), "reduce"),
        (relay.transpose(x), "transpose"),
        (relay.layout_transform(x, "NCHW", "NHWC"), "layout_transform"),
        (relay.nn.max_pool2d(x, (2, 2)), "pool"),
        (relay.nn.avg_pool2d(x, (2, 3)), "pool"),
        (relay.nn.global_avg_pool2d(x), "adaptive_pool"),
    ]:
        check(expr, t, kind)


def test_unsupported_layout_and_dtype():
    x = relay.var("x", shape=(2, 4), dtype="float64")
    y = relay.var("w", shape=(2, 4), dtype="float64")
    t = Target("llvm -device=flex_cpu")
    with pytest.raises((ValueError, tvm.error.TVMError), match="dtype"):
        get_valid_implementations(*args(relay.nn.dense(x, y)), t)
    image = relay.var("image", shape=(1, 1, 7, 7, 4))
    w = relay.var("w", shape=(8, 4, 3, 3))
    with pytest.raises((ValueError, tvm.error.TVMError), match="layout"):
        get_valid_implementations(*args(relay.nn.conv2d(image, w, data_layout="NCHW4c")), t)


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_window_and_softmax(kind):
    target = Target(f"{kind} -device=flex_cpu")
    x = relay.var("x", shape=(1, 5, 7, 3), dtype="int8")
    patches = relay.sliding_window(x, 1, (3, 3, 3), (2, 2, 3))
    window = check(patches, target, "sliding_window")
    scores = relay.var("scores", shape=(2, 3))
    softmax = check(relay.nn.softmax(scores, axis=1), target, "softmax")
    if kind == "llvm":
        a = np.arange(105, dtype="int8").reshape(1, 5, 7, 3) - 42
        ref = np.lib.stride_tricks.sliding_window_view(a, (3, 3, 3), axis=(1, 2, 3))
        y = tvm.nd.empty((1, 2, 3, 1, 3, 3, 3), "int8")
        tvm.build(window, target=target)(tvm.nd.array(a), y)
        np.testing.assert_array_equal(y.numpy(), ref[:, ::2, ::2])
        b = np.array([[1, 2, 3], [105, 104, 100]], dtype="float32")
        z = tvm.nd.empty((2, 3), "float32")
        tvm.build(softmax, target=target)(tvm.nd.array(b), z)
        e = np.exp(b - b.max(axis=1, keepdims=True))
        np.testing.assert_allclose(z.numpy(), e / e.sum(axis=1, keepdims=True), rtol=1e-6)
