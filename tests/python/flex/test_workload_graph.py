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

"""Relay graph traversal distinguishes workloads, occurrences and tensor references."""

import json
import os
import subprocess
import sys
import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.workload import Report, constant_id, describe


def graph(name="x", distinct=True):
    x = relay.var(name, shape=(1, 3), dtype="float32")
    w = relay.var("w", shape=(2, 3), dtype="float32")
    a = relay.nn.dense(x, w)
    b = relay.nn.dense(x, w) if distinct else a
    return tvm.IRModule.from_expr(relay.Function([x, w], relay.Tuple([a, relay.add(a, b)])))


def test_occurrences_and_binding():
    mod = graph()
    prior = mod.astext()
    params = {"w": np.ones((2, 3), dtype="float32")}
    report = describe(mod, params)
    assert [c.operator for c in report.occurrences] == ["nn.dense", "nn.dense", "add"]
    a, b, c = report.occurrences
    assert len(report.workloads) == 2 and a.workload_id == b.workload_id
    assert [e.source for e in c.arguments] == [a.id, b.id]
    assert [e.source for e in report.outputs] == [a.id, c.id]
    assert len(report.inputs) == len(report.constants) == 1
    assert report.inputs[0].name == "x"
    assert mod.astext() == prior and len(mod["main"].params) == 2
    assert np.all(params["w"] == 1)
    repeated = describe(graph(distinct=False), params)
    assert len(repeated.occurrences) == 2
    assert repeated.occurrences[-1].arguments[0] == repeated.occurrences[-1].arguments[1]
    assert describe(mod, params) == report


def test_binding_and_payload_do_not_leak_into_workload_keys():
    params = {"w": np.ones((2, 3), dtype="float32")}
    a = describe(graph(), params)
    b = describe(graph("renamed"), {"w": tvm.nd.array(-params["w"])})
    unbound = describe(graph())
    assert a.workloads == b.workloads == unbound.workloads
    assert set(a.constants) != set(b.constants) and not unbound.constants
    assert len(unbound.inputs) == 2
    x = relay.var("x", shape=(1, 3))
    literal = describe(tvm.IRModule.from_expr(relay.nn.dense(x, relay.const(params["w"]))))
    assert literal.occurrences[0].workload_id == a.occurrences[0].workload_id
    assert set(literal.constants) == set(a.constants)


def test_let_and_tuple_ports():
    x = relay.var("x", shape=(2, 4))
    shared = relay.var("shared")
    split = relay.split(shared, 2, axis=1)
    body = relay.Let(
        shared, relay.add(x, x), relay.Tuple([split[1], relay.add(split[0], split[1])])
    )
    report = describe(tvm.IRModule.from_expr(relay.Function([x], body)))
    assert [c.operator for c in report.occurrences] == ["add", "split", "add"]
    assert report.outputs[0].port == 1
    assert [e.port for e in report.occurrences[-1].arguments] == [0, 1]
    assert report.occurrences[1].arguments[0].source == report.occurrences[0].id
    assert "split" in " ".join(report.warnings)


def test_dynamic_dimensions_and_unknown_operator():
    for batch in (tvm.tir.Any(), tvm.tir.Var("batch", "int32")):
        x = relay.var("x", shape=(batch, 4))
        report = describe(tvm.IRModule.from_expr(relay.exp(relay.add(x, x))))
        add, exp = report.occurrences
        assert report.workloads[add.workload_id].arithmetic.adds is None
        assert not report.workloads[exp.workload_id].supported
        assert "exp" in " ".join(report.warnings)
        assert type(report).from_json(report.to_json()) == report


def test_input_validation():
    with pytest.raises(ValueError, match="w"):
        describe(graph(), {"w": np.ones((3, 4), dtype="float32")})
    with pytest.raises(ValueError, match="w"):
        describe(graph(), {"w": np.ones((2, 3), dtype="int8")})
    with pytest.raises(ValueError, match="main"):
        describe(tvm.IRModule())


def test_independent_processes():
    code = """
import sys
from tvm import relay, IRModule
from tvm.flex.workload import describe
x=relay.var("x",shape=(1,3),dtype="float32")
print(describe(IRModule.from_expr(relay.add(x,x))).to_json())
assert "tvm.driver.tvmc" not in sys.modules
assert "tvm.tir.tensor_intrin" not in sys.modules
"""
    outputs = [
        subprocess.check_output(
            [sys.executable, "-c", code], text=True, env=dict(os.environ, PYTHONHASHSEED=seed)
        )
        for seed in ("3", "57")
    ]
    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0])["version"] == 1


def test_nested_tuples_and_constant_outputs():
    x = relay.var("x", shape=(3,))
    y = relay.add(x, x)
    nested = relay.Tuple([relay.Tuple([y, x]), relay.const(42)])
    out = relay.Tuple([relay.TupleGetItem(nested, 0), relay.TupleGetItem(nested, 1)])
    report = describe(tvm.IRModule.from_expr(out))
    assert [e.source for e in report.outputs] == ["call0", "arg0", *report.constants]
    assert len(report.occurrences) == 1
    assert next(iter(report.constants.values())).shape == ()


def test_weight_role_and_optional_span():
    mod = graph()
    x, w = mod["main"].params
    call = relay.nn.dense(x, w)
    span = tvm.ir.Span(tvm.ir.SourceName("layer/source"), 1, 1, 0, 7)
    annotated = relay.Call(call.op, call.args, call.attrs, span=span)
    params = {"w": np.full((2, 3), 5, "float32")}
    report = describe(tvm.IRModule.from_expr(annotated), params)
    (layer,) = report.occurrences
    assert layer.weight.constant_id == layer.arguments[1].source
    assert layer.weight.analysis.minimum == 5 and layer.weight.analysis.elements == 6
    assert layer.source_name == "layer/source"
    assert layer.workload_id == describe(mod, params).occurrences[0].workload_id


def test_reject_control_flow():
    x = relay.var("x", shape=(2,))
    cond = relay.var("cond", shape=(), dtype="bool")
    expr = relay.If(cond, x, relay.add(x, x))
    with pytest.raises(ValueError, match="If"):
        describe(tvm.IRModule.from_expr(expr))


def test_transposed_bound_constant_and_indirect_qdq():
    data = np.arange(6, dtype="int8").reshape(3, 2)
    raw = relay.const(data)
    x = relay.var("x", shape=(1, 3))
    transformed = relay.transpose(relay.cast(relay.reshape(raw, (3, 2)), "float32"))
    report = describe(tvm.IRModule.from_expr(relay.nn.dense(x, transformed)))
    assert not report.warnings
    layer = report.occurrences[-1]
    assert layer.weight.constant_id == constant_id(data.T.astype("float32"))
    assert report.constants[layer.weight.constant_id].shape == (2, 3)
    assert layer.weight.analysis.raw_bytes == 24
    # With explicit dequantization, characterize the underlying integer storage.
    deq = relay.qnn.op.dequantize(
        raw, relay.const([0.5, 0.25], "float32"), relay.const([2, 3], "int32"), axis=1
    )
    report = describe(tvm.IRModule.from_expr(relay.nn.dense(x, relay.transpose(deq))))
    layer = report.occurrences[-1]
    assert layer.weight.constant_id == constant_id(data)
    assert layer.weight.analysis.raw_bytes == 6 and layer.weight.analysis.real_zeros == 2


def test_transformed_qnn_parameter_is_resolved():
    x = relay.var("x", shape=(1, 3), dtype="int8")
    s = relay.reshape(relay.const([[0.25, 0.5, 1.0]], "float32"), (3,))
    expr = relay.qnn.op.dequantize(x, s, relay.const(0, "int32"), axis=1)
    report = describe(tvm.IRModule.from_expr(expr))
    assert report.workloads[report.occurrences[-1].workload_id].quantization[0].scale == (
        0.25,
        0.5,
        1.0,
    )


def test_weight_report_rejects_mismatched_sizes():
    report = describe(graph(), {"w": np.ones((2, 3), "float32")})
    raw = report.to_dict()
    candidate = raw["occurrences"][0]["weight"]["analysis"]["candidates"][1]
    assert candidate["stored_bytes"] == 8
    for key in ("raw_bytes", "elements"):
        raw = report.to_dict()
        raw["occurrences"][0]["weight"]["analysis"][key] += 1
        with pytest.raises(ValueError, match=key):
            Report.from_json(json.dumps(raw))
    raw = report.to_dict()
    raw["occurrences"][0]["weight"]["analysis"]["candidates"][1]["stored_bytes"] += 1
    with pytest.raises(ValueError, match="stored_bytes"):
        Report.from_json(json.dumps(raw))
