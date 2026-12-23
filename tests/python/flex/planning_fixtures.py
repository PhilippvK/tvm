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

"""Small serial plans. The callbacks supply synthetic evidence only."""

import numpy as np
import tvm
from tvm import relay
from tvm.flex.dispatch import space, tuning

from compiler_fixtures import CPU, extract, one_dense
from space_fixtures import option_target

SMALL = space.Config(orders=("mn",), row_tiles=(1, 3), unroll=(), max_schedules=3)
SCALAR = CPU.split(" -intrinsics")[0]


def three():
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = np.arange(32, dtype="int8").reshape(4, 8)
    weights = (relay.const(w), relay.const(w + 1), relay.var("w", shape=(4, 8), dtype="int8"))
    calls = [relay.nn.dense(x, t, out_dtype="int32") for t in weights]
    return tvm.IRModule.from_expr(relay.Tuple([*calls, calls[0]]))


def create(mod=None, *, budget=4, config=SMALL, seed=5, baseline="both", **kwargs):
    base = extract(one_dense() if mod is None else mod, **kwargs)
    return tuning.create(base, budget=budget, seed=seed, config=config, baseline=baseline)


def submit_fake(plan, ledger, db, *, cost=4, correct=True, launch=True, repeat=None):
    """The fake builder consumes 2 units of compile effort, the fake runner 3."""
    ledger = plan.submit(ledger, repeat=repeat)
    ledger = plan.built(ledger, compile_us=2)
    evidence = plan.observe(
        ledger, db, run_secs=[cost * 1e-6] * 2, correct=correct, launch_ok=launch, timestamp=1
    )
    return plan.complete(ledger, evidence, database=db, run_us=3, wall_us=6)
