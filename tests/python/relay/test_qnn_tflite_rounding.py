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
"""QNN double rounding respects explicit settings and does not mutate Relay attributes."""

import pytest
import tvm
import tvm.testing
from tvm import relay


@pytest.fixture(autouse=True)
def target_context():
    with tvm.target.Target("llvm"):
        yield


def requantize(**kwargs):
    x = relay.var("x", shape=(4,), dtype="int32")
    expr = relay.qnn.op.requantize(
        x, relay.const(0.375), relay.const(0), relay.const(1.0), relay.const(0), **kwargs
    )
    mod = tvm.IRModule.from_expr(relay.Function([x], expr))
    return relay.transform.InferType()(mod)


@pytest.mark.parametrize("setting", [{"rounding": "TONEAREST"}, {"compute_dtype": "float32"}])
@pytest.mark.parametrize("scope", ["op", "config"])
def test_conflicting_policy(setting, scope):
    mod = requantize(**(setting if scope == "op" else {}))
    with relay.qnn.requantize_config(**(setting if scope == "config" else {})):
        with tvm.transform.PassContext(config={"tir.tflite_double_rounding": True}):
            with pytest.raises(tvm.error.TVMError, match="tir.tflite_double_rounding"):
                relay.qnn.transform.CanonicalizeOps()(mod)
        relay.qnn.transform.CanonicalizeOps()(mod)


def test_scoped_requantization():
    mod = requantize()
    attrs = mod["main"].body.attrs
    with tvm.transform.PassContext(config={"tir.tflite_double_rounding": True}):
        lowered = relay.qnn.transform.CanonicalizeOps()(mod)
        assert "fixed_point_multiply" in lowered.astext()
    assert attrs.compute_dtype == "None"
    assert attrs.rounding == "None"
    with relay.qnn.requantize_config(compute_dtype="float32"):
        lowered = relay.qnn.transform.CanonicalizeOps()(mod)
        assert "fixed_point_multiply" not in lowered.astext()


@tvm.testing.requires_llvm
def test_extraction_preserves_q31_on_sse():
    """The same model should produce different TIR under the two explicit policies."""
    target = tvm.target.Target("llvm -mcpu=penryn -num-cores=1")
    if not tvm.target.codegen.target_has_features("sse4.1", target):
        pytest.skip("SSE4.1 target required")
    mod = requantize()
    for enabled in (False, True, False):
        with tvm.transform.PassContext(config={"tir.tflite_double_rounding": enabled}):
            tasks = tvm.meta_schedule.relay_integration.extract_tasks(
                mod, target=target, params={}, include_simple_tasks=True
            )
        assert tasks
        ops = []

        def collect(node):
            if isinstance(node, tvm.tir.Call) and isinstance(node.op, tvm.ir.Op):
                ops.append(node.op.name)

        for task in tasks:
            tvm.tir.stmt_functor.post_order_visit(task.dispatched[0]["main"].body, collect)
        assert ("tir.q_multiply_shift" in ops) == enabled


@tvm.testing.requires_llvm
def test_implicit_dtype_in_rounding_scope():
    with tvm.target.Target("llvm -mcpu=penryn"):
        with tvm.transform.PassContext(config={"tir.tflite_double_rounding": True}):
            with relay.qnn.requantize_config(rounding="UPWARD"):
                lowered = relay.qnn.transform.CanonicalizeOps()(requantize())
    assert "fixed_point_multiply" in lowered.astext()


@tvm.testing.requires_llvm
def test_existing_implicit_config_is_not_an_explicit_dtype():
    """A user selecting only rounding outside compilation did not request float32."""
    with tvm.target.Target("llvm -mcpu=penryn"):
        with relay.qnn.requantize_config(rounding="UPWARD"):
            with tvm.transform.PassContext(config={"tir.tflite_double_rounding": True}):
                lowered = relay.qnn.transform.CanonicalizeOps()(requantize())
            assert "fixed_point_multiply" in lowered.astext()
            if tvm.target.codegen.target_has_features("sse4.1"):
                normal = relay.qnn.transform.CanonicalizeOps()(requantize())
                assert "fixed_point_multiply" not in normal.astext()
