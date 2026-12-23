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

"""Host regression for the late TFLite double-rounding pass."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tvm
from tvm import te, tir
from tvm.flex.intrin.harness import _host

from .protocol import Case, check


def check_rounding(target):
    """Run both signs of a tie that would round differently in a single step."""
    _host(target)
    target = tvm.target.Target(target)
    x, m, s = [te.placeholder((2,), dtype="int32", name=name) for name in ("x", "m", "s")]
    y = te.compute((2,), lambda i: tir.q_multiply_shift(x[i], m[i], 31, s[i]))
    name = "flex_check_rounding"
    with tvm.transform.PassContext(config={"tir.tflite_double_rounding": True}):
        lib = tvm.build(te.create_schedule(y.op), [x, m, s, y], target=target, name=name)
    # The high multiply rounds to +/-30464. Dividing by 512 gives +/-59.5.
    case = Case(
        tuple(
            np.asarray(pair, dtype="int32")
            for pair in ((35713, -35713), (1831844131, 1831844131), (-9, -9))
        ),
        (np.asarray([60, -60], dtype="int32"),),
    )
    with TemporaryDirectory() as work:
        if target.kind.name == "c":
            path = str(Path(work) / "rounding.so")
            lib.export_library(path, cc="gcc")
            lib = tvm.runtime.load_module(path)
        result = []

        def invoke(*args):
            lib[name](*(tvm.nd.from_dlpack(a) for a in args))
            result.extend(map(int, args[-1]))

        outcome = check(case, invoke)
        if not outcome.ok:
            raise ValueError(f"TFLite rounding regression: {outcome.reason}")
        return tuple(result)
