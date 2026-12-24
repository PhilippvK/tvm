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

"""An AOT model must write each caller-owned output, even for shared Relay values."""

import numpy as np
import pytest

import tvm
from tvm import relay, tir
from tvm.relay.backend import Executor
from tvm.relay.backend.aot import AOTLowerMain, CallType
from tvm.testing.aot import AOTTestModel, AOTTestRunner, compile_models, run_and_check


def _model(case):
    data = np.arange(1, 13, dtype="int32").reshape(4, 3) * 257
    x = relay.var("x", shape=data.shape, dtype=str(data.dtype))
    names = None
    if case == "shared":
        # The primary result still feeds a later consumer. Neither call may be repeated.
        value = relay.var("value", shape=data.shape, dtype=str(data.dtype))
        negated = relay.negative(value)
        body = relay.Let(value, x + x, relay.Tuple([value, negated, value, value, negated]))
        expected = [data * 2, data * -2, data * 2, data * 2, data * -2]
        names = ["left", "right", "left_again", "left_last", "right_again"]
    elif case == "passthrough":
        constant = np.array([4, -2, -3, 5, 6], dtype="int8")
        c = relay.const(constant)
        body = relay.Tuple([x, c, x, c])
        expected = [data, constant, data, constant]
    elif case == "nested":
        # A tuple-valued projection and the scalar field after it are both returned twice.
        pair = relay.Tuple([relay.Tuple([x, x + x]), relay.const(-73, "int32")])
        outputs = [relay.TupleGetItem(pair, i) for i in (0, 1)]
        body = relay.Tuple(outputs * 2)
        expected = [data, data * 2, np.array(-73, dtype="int32")] * 2
    elif case == "split":
        # Separate TupleGetItems refer to the same field of a multi-result call.
        pair = relay.split(x, 2, axis=0).tuple_value
        first = relay.TupleGetItem(pair, 0)
        second = relay.TupleGetItem(pair, 1)
        body = relay.Tuple([second, relay.Tuple([first, relay.TupleGetItem(pair, 1)]), first])
        a, b = np.split(data, 2)
        expected = [b, a, b, a]
    else:
        assert case == "distinct"
        body = relay.Tuple([x + x, relay.negative(x)])
        expected = [data * 2, -data]
    fn = relay.Function([x], body)
    if names:
        fn = fn.with_attr("output_tensor_names", names)
    else:
        names = [f"output{i}" for i in range(len(expected))]
    return AOTTestModel(tvm.IRModule.from_expr(fn), {"x": data}, dict(zip(names, expected)))


def _compile(case, interface, unpacked, usmp):
    runner = AOTTestRunner(pass_config={"tir.usmp.enable": usmp})
    models = compile_models(
        _model(case), interface, unpacked, enable_op_fusion=False, pass_config=runner.pass_config
    )
    return models, runner


@pytest.mark.parametrize(
    "interface,unpacked,usmp",
    [("c", True, False), ("c", True, True), ("packed", False, True), ("packed", True, False)],
)
@pytest.mark.parametrize("case", ["shared", "passthrough", "nested", "split", "distinct"])
def test_crt_output_ports(case, interface, unpacked, usmp):
    models, runner = _compile(case, interface, unpacked, usmp)
    run_and_check(models, runner, interface)


@pytest.mark.parametrize("case,copies", [("shared", 3), ("distinct", 0)])
@pytest.mark.parametrize("interface", ["c", "packed"])
def test_runner_writes_secondary_ports_after_checked_calls(case, copies, interface):
    models, _ = _compile(case, interface, interface == "c", False)
    mod = models[0].executor_factory.lowered_ir_mods.items()[0][1]
    runner = mod["__tvm_main__"]
    # Direct calls have a TIR check. CodeGenCHost emits the check for CPacked calls.
    checked = tvm.ir.Op.get("tir.tvm_check_return" if interface == "c" else "tir.tvm_call_cpacked")
    events = []

    def visit(node):
        if isinstance(node, tir.Call) and node.op.same_as(checked):
            events.append("call")
        if isinstance(node, tir.BufferStore):
            events.append("copy")

    tir.stmt_functor.post_order_visit(runner.body, visit)
    assert events == ["call", "call"] + ["copy"] * copies


@pytest.mark.parametrize("kind", ["c", "llvm"])
@pytest.mark.parametrize("usmp", [False, True])
def test_cpp_runner_repeated_outputs(tmp_path, kind, usmp):
    x = relay.var("x", shape=(3, 5), dtype="float32")
    value = x + x
    mod = tvm.IRModule.from_expr(relay.Tuple([value, relay.negative(value), value]))
    with tvm.transform.PassContext(
        opt_level=0, config={"tir.disable_vectorize": True, "tir.usmp.enable": usmp}
    ):
        factory = relay.build(mod, target=kind, executor=Executor("aot"))
    path = str(tmp_path / "model.so")
    factory.export_library(path, cc="gcc", options=["-O2"])
    module = tvm.runtime.load_module(path)
    runner = tvm.runtime.executor.AotModule(module["default"](tvm.cpu(0)))
    for offset in (0.25, -13.5):
        data = np.arange(15, dtype="float32").reshape(3, 5) + offset
        runner.set_input(x=data)
        runner.run()
        for i, expected in enumerate((data * 2, data * -2, data * 2)):
            np.testing.assert_array_equal(runner.get_output(i).numpy(), expected)


@pytest.mark.parametrize("call_type", [CallType.Packed, CallType.CPacked, CallType.Unpacked])
@pytest.mark.parametrize("nested", [False, True])
def test_lower_main_writes_repeated_input_and_constant(call_type, nested):
    """Test the standalone lowering pass independently of relay.build."""
    x = relay.var("x", shape=(3, 5), dtype="int32")
    c = relay.const(5, "int32")
    fields = [x, c]
    sizes = [60, 4]
    if nested:
        # Field 0 occupies two flattened ports, so field 1 starts at port 2.
        pair = relay.Tuple([relay.Tuple(fields), relay.const(27, "int32")])
        fields = [relay.TupleGetItem(pair, i) for i in (0, 1)]
        sizes.append(4)
    mod = tvm.IRModule.from_expr(relay.Tuple(fields * 2))
    host = tvm.target.Target("llvm")
    config = tvm.target.make_compilation_config(
        tvm.transform.PassContext(), tvm.target.Target(host, host=host)
    )
    mod = relay.transform.PlanDevices(config)(mod)
    mod = relay.transform.InferType()(mod)
    runner = AOTLowerMain("test", config, call_type)(mod)["__tvm_main__"]
    outputs = [runner.buffer_map[p].data for p in runner.attrs["output_vars"]]
    writes = []

    def visit(stmt):
        if isinstance(stmt, tir.LetStmt) and isinstance(stmt.body, tir.For):
            store = stmt.body.body
            assert isinstance(store, tir.BufferStore) and isinstance(store.value, tir.Let)
            writes.append((stmt.value, store.value.value, int(stmt.body.extent)))

    tir.stmt_functor.post_order_visit(runner.body, visit)
    assert [n for _, _, n in writes] == sizes * 2
    assert len(outputs) == len(writes)
    for (dst, _, _), output in zip(writes, outputs):
        assert dst.same_as(output)
    for i, (_, src, _) in enumerate(writes[len(sizes) :]):
        assert src.same_as(outputs[i])
