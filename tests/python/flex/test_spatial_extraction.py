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

"""FLEX extraction runs Relay expression simplification on independent primitives."""

import tvm
from tvm import relay
from tvm.flex.dispatch.compiler.extraction import _infer
from tvm.flex.dispatch.compiler.materialize import Primitive


def test_simplification_sees_only_one_primitive(monkeypatch):
    sizes = []
    original = relay.transform.SimplifyExpr

    def track_simplification(*args, **kwargs):
        run = original(*args, **kwargs)

        def observed(mod):
            sizes.append(len(mod.functions))
            return run(mod)

        return observed

    primitives = []
    for n in (1, 4, 8, 9):
        x = relay.var("data", shape=(n,), dtype="float32")
        fn = relay.Function([x], relay.cast(x + x, "float32"))
        primitives.append(Primitive(fn, (0,), None, None))
    single = [_infer([p])[0] for p in primitives]
    monkeypatch.setattr(relay.transform, "SimplifyExpr", track_simplification)
    result = _infer(primitives)
    assert sizes == [1] * len(primitives)
    for expected, actual in zip(single, result):
        tvm.ir.assert_structural_equal(actual.function, expected.function)
        assert actual.arguments == expected.arguments
