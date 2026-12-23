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

"""An internal two-input contraction with explicit kernel and packed layout identity."""

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.contrib import graph_executor
from tvm.flex.target import resolve

HOST = "-device=flex_cpu -profile=host_scalar -intrinsics=portable_multi_dotp,portable_dotp"


def test_internal_op():
    target = tvm.target.Target("llvm " + HOST)
    state = resolve(target)
    entry = state.profile.catalog.get("i8_multi4")
    op = tvm.ir.Op.get("nn.flex_packed_dense")
    strategy = op.get_attr("FTVMStrategy")
    assert strategy.has_specialization("flex_cpu")
    assert not strategy.has_specialization("arm_cpu")
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = relay.var("w", shape=(2, 2, 4, 4), dtype="int8")
    attrs = tvm.ir.make_node(
        "relay.attrs.FlexPackedDenseAttrs",
        kernel_id=entry.id,
        kernel_digest=entry.digest,
        runtime_mode="cpp",
    )
    call = relay.Call(op, [x, w], attrs)
    mod = relay.transform.InferType()(tvm.IRModule.from_expr(call))
    assert tuple(mod["main"].body.checked_type.shape) == (3, 8)
    assert mod["main"].body.checked_type.dtype == "int32"
    assert mod["main"].body.attrs.kernel_digest == entry.digest
    loaded = tvm.ir.load_json(tvm.ir.save_json(mod))
    tvm.ir.assert_structural_equal(mod, loaded)

    # Replaying the same IR against a catalog without this definition must fail closed.
    with pytest.raises((ValueError, tvm.error.TVMError), match="(catalog|kernel|unknown)"):
        relay.build(loaded, target="llvm -device=flex_cpu -profile=host_scalar")
    built = relay.build(loaded, target=target)
    graph = graph_executor.GraphModule(built["default"](tvm.cpu(0)))
    a = np.arange(24, dtype="int8").reshape(3, 8)
    b = np.arange(64, dtype="int8").reshape(8, 8)
    packed = b.reshape(2, 4, 2, 4).transpose(0, 2, 1, 3).copy()
    graph.run(x=a, w=packed)
    np.testing.assert_array_equal(graph.get_output(0).numpy(), a.astype("int32") @ b.T)


def execute(tmp_path, target, mod, params, inputs, selected=True):
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    packed = "flex_packed_dense" in lib.get_graph_json()
    assert packed == selected
    if target.startswith("c "):
        assert ("flex_uk_" in lib.get_lib().get_source()) == selected
        path = str(tmp_path / ("host_packed.so" if selected else "host_scalar.so"))
        lib.export_library(path, cc="gcc")
        lib = tvm.runtime.load_module(path)
    graph = graph_executor.GraphModule(lib["default"](tvm.cpu(0)))
    graph.run(**inputs)
    return [graph.get_output(i).numpy() for i in range(graph.get_num_outputs())]


def matrix(dtype, n=8, k=12, m=3):
    x = relay.var("x", shape=(m, k), dtype=dtype)
    w = relay.var("w", shape=(n, k), dtype=dtype)
    out = "float32" if dtype == "float32" else "int32"
    expr = relay.nn.dense(x, w, out_dtype=out)
    bias = relay.const(np.arange(n, dtype=out))
    rng = np.random.default_rng(42)
    a = rng.integers(-128, 128, size=(m, k)).astype(dtype)
    b = rng.integers(-128, 128, size=(n, k)).astype(dtype)
    return tvm.IRModule.from_expr(relay.Function([x, w], expr + bias)), {"w": b}, {"x": a}


@pytest.mark.parametrize("backend", ["c", "llvm"])
@pytest.mark.parametrize(
    "dtype,n,entry", [("int8", 8, "i8_multi4"), ("int8", 5, "i8_dot4"), ("float32", 8, "f32_dot4")]
)
def test_dense_from_parameters(tmp_path, backend, dtype, n, entry):
    from tvm.flex.intrin.packing import unpack_weight
    from tvm.flex.target.legality import prepare_lowering

    target = backend + " " + HOST
    scalar = target.split(" -intrinsics")[0]
    mod, params, feed = matrix(dtype, n)
    before = tvm.ir.save_json(mod)
    weight = params["w"].copy()
    typed, bound = prepare_lowering(mod, params, target)
    assert not bound
    call = typed["main"].body.args[0]
    assert call.op.name == "nn.flex_packed_dense" and call.attrs.kernel_id == entry
    assert isinstance(call.args[1], relay.Constant)
    kernel = resolve(target).profile.catalog.get(entry)
    np.testing.assert_array_equal(unpack_weight(call.args[1].data.numpy(), kernel), weight)
    (native,) = execute(tmp_path, target, mod, params, feed)
    # The scalar Relay build may cache inferred types on the input module.
    assert tvm.ir.save_json(mod) == before
    (original,) = execute(tmp_path, scalar, mod, params, feed, False)
    np.testing.assert_array_equal(native, original)
    np.testing.assert_array_equal(native, feed["x"].astype(native.dtype) @ weight.T + np.arange(n))
    np.testing.assert_array_equal(params["w"], weight)


@pytest.mark.parametrize("backend", ["c", "llvm"])
def test_mixed_occurrences_and_dynamic_weight(tmp_path, backend):
    target = backend + " " + HOST
    x = relay.var("x", shape=(2, 8), dtype="int8")
    w = relay.var("w", shape=(8, 8), dtype="int8")
    b = np.arange(64, dtype="int8").reshape(8, 8) - 22
    a = np.arange(16, dtype="int8").reshape(2, 8) - 11
    # The first two calls share shape and dtype. Only one weight is constant.
    exprs = [relay.nn.dense(x, src, out_dtype="int32") for src in (relay.const(b), w)]
    exprs.append(
        relay.nn.dense(
            relay.strided_slice(x, [0, 0], [2, 7]), relay.const(b[:, :7]), out_dtype="int32"
        )
    )
    mod = tvm.IRModule.from_expr(relay.Function([x, w], relay.Tuple(exprs)))
    from tvm.flex.target.legality import prepare_lowering

    rewritten, _ = prepare_lowering(mod, {}, target)
    calls = rewritten["main"].body.fields
    assert [str(call.attrs.kernel_id) for call in calls[:2]] == ["i8_multi4", "i8_dot4"]
    assert calls[2].op.name == "nn.dense"
    got = execute(tmp_path, target, mod, {}, {"x": a, "w": b + 1})
    for result, weights in zip(got, (b, b + 1, b[:, :7])):
        np.testing.assert_array_equal(result, a[:, : weights.shape[1]].astype("int32") @ weights.T)


@pytest.mark.parametrize("backend", ["c", "llvm"])
@pytest.mark.parametrize("dtype", ["int8", "float32"])
def test_pointwise(tmp_path, backend, dtype):
    target = backend + " " + HOST
    a = (np.arange(2 * 2 * 3 * 8).reshape(2, 2, 3, 8) - 38).astype(dtype)
    w = (np.arange(32).reshape(1, 1, 8, 4) - 13).astype(dtype)
    out = "float32" if dtype == "float32" else "int32"
    x = relay.var("x", shape=a.shape, dtype=dtype)
    # Exercise the offline constant view path and original output shape.
    kernel = relay.transpose(relay.const(w.transpose(3, 2, 0, 1)), axes=(2, 3, 1, 0))
    expr = relay.nn.conv2d(x, kernel, data_layout="NHWC", kernel_layout="HWIO", out_dtype=out)
    mod = tvm.IRModule.from_expr(expr)
    (got,) = execute(tmp_path, target, mod, {}, {"x": a})
    (scalar,) = execute(tmp_path, target.split(" -intrinsics")[0], mod, {}, {"x": a}, False)
    np.testing.assert_array_equal(got, a.astype(out) @ w[0, 0].astype(out))
    np.testing.assert_array_equal(got, scalar)


@pytest.mark.parametrize("backend", ["c", "llvm"])
@pytest.mark.parametrize("dtype,zero", [("uint8", 128), ("int8", 0), ("uint8", 127)])
@pytest.mark.parametrize("pointwise", [True, False])
def test_centered_quantized(tmp_path, backend, dtype, zero, pointwise):
    target = backend + " " + HOST
    a = np.resize(
        np.array([0, 128, 255, 1, 127, 254, 64, 3, 2, 0, 151], "uint8"),
        (1, 2, 3, 8) if pointwise else (6, 8),
    )
    b = np.resize(np.array([-128, 127, 1, -1, 2, -3, 64], "int32"), (4, 8))
    b = (b + (128 if dtype == "uint8" else 0)).astype(dtype)
    x = relay.var("x", shape=a.shape, dtype="uint8")
    w = b.T.reshape(1, 1, 8, 4) if pointwise else b
    params = (
        x,
        relay.const(w),
        relay.const(128),
        relay.const(np.full(4, zero, "int32")),
        relay.const(0.125),
        relay.const(np.array([0.25, 0.5, 0.125, 0.25], "float32")),
    )
    if pointwise:
        expr = relay.qnn.op.conv2d(
            *params,
            channels=4,
            kernel_size=(1, 1),
            data_layout="NHWC",
            kernel_layout="HWIO",
            out_dtype="int32",
        )
    else:
        expr = relay.qnn.op.dense(*params, units=4, out_dtype="int32")
    mod = tvm.IRModule.from_expr(expr)
    (got,) = execute(tmp_path, target, mod, {}, {"x": a}, zero != 127)
    ref = (a.astype("int32") - 128) @ (b.astype("int32") - zero).T
    np.testing.assert_array_equal(got, ref)


def test_constant_contraction_is_left_to_the_host_evaluator(tmp_path):
    from tvm.flex.target import assess
    from tvm.flex.workload import describe

    a = np.arange(16, dtype="int8").reshape(2, 8)
    b = np.arange(32, dtype="int8").reshape(4, 8)
    x = relay.const(a) + relay.const(1, "int8")
    expr = relay.nn.dense(x, relay.const(b), out_dtype="int32")
    mod = tvm.IRModule.from_expr(expr)
    target = "llvm " + HOST
    layer = assess(target, describe(mod)).layers[-1]
    assert layer.selected is None
    assert "constant" in {r.code for c in layer.candidates for r in c.reasons}
    (result,) = execute(tmp_path, target, mod, {}, {}, False)
    np.testing.assert_array_equal(result, (a.astype("int32") + 1) @ b.T)
