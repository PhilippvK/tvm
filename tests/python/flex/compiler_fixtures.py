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

"""Host-only compiler studies. Durations are synthetic and never measured."""


import numpy as np
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc

from dispatch_fixtures import CPU, EXACT, PROOF, dense_graph, find


def extract(mod=None, target=CPU, **kwargs):
    options = dict(numerical=EXACT, toolchain="host-test-v1", protocol="two-repeats-v1")
    return fc.extract(dense_graph() if mod is None else mod, target, **{**options, **kwargs})


def get_task(ex, variant_id, index=0):
    return find(ex.study.tasks, find(ex.study.variants, variant_id).steps[index].task)


def one_dense(m=3, n=4, k=8, *, dynamic=False):
    x = relay.var("x", shape=(m, k), dtype="int8")
    w = (
        relay.var("w", shape=(n, k), dtype="int8")
        if dynamic
        else relay.const(np.arange(n * k, dtype="int8").reshape(n, k))
    )
    return tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32"))
