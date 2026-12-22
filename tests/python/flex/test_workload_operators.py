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

"""Named axes, grouped reductions and nominal counts before target rewrites."""

import pytest
import tvm
from tvm import relay
from tvm.flex.workload import Arithmetic, Gemm, describe


def work(expr):
    report = describe(tvm.IRModule.from_expr(expr))
    assert not report.warnings
    return report.workloads[report.occurrences[-1].workload_id]


def test_batched_dense_and_symbolic_batch():
    weight = relay.var("w", shape=(7, 11))
    for batch, m in ((3, 6), (tvm.tir.Any(), None)):
        x = relay.var("x", shape=(batch, 2, 11))
        w = work(relay.nn.dense(x, weight))
        assert w.op == "dense" and w.gemm == Gemm(1, m, 7, 11)
        assert w.reduction == {"K": 11}
        assert w.inputs[1].axes == ("N", "K") and w.outputs[0].axes[-1] == "N"
        assert w.accumulator.dtype == "float32" and w.accumulator.fits is None
        assert w.arithmetic == Arithmetic(42 if m else None, 462 if m else None, 0, 0, 0)


def test_broadcast_add():
    a = relay.var("a", shape=(2, 1, 5))
    b = relay.var("b", shape=(3, 1))
    w = work(relay.add(a, b))
    assert w.attributes["broadcast_axes"] == ((1,), (0, 2))
    assert w.gemm is None and not w.reduction
    assert w.arithmetic == Arithmetic(30, 0, 30, 0, 0)
