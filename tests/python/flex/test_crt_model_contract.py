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

"""Provider-independent signed CRT lowering and replay contracts."""

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.driver import flex
from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.compiler.crt import contract
from tvm.flex.target import resolve

from crt_fixtures import compiled


def test_existing_portable_dot_is_a_legal_crt_kernel(tmp_path):
    """The same builtin kernel works without any vendor family or extension."""
    target = "c -device=flex_cpu -profile=portable_crt -intrinsics=portable_dotp"
    x = np.arange(60, dtype="int8").reshape(5, 12) - 30
    w = np.arange(84, dtype="int8").reshape(7, 12) - 42
    data = relay.var("x", shape=x.shape, dtype="int8")
    mod = tvm.IRModule.from_expr(relay.nn.dense(data, relay.const(w), out_dtype="int32"))
    report = flex.describe(flex.Model(mod, {}))
    work = report.workloads[report.occurrences[0].workload_id]
    spec = fc.CRTContraction("direct", kernel="i8_dot4")
    state = resolve(target)
    assert state.enabled == ("portable_dotp",)
    g, entry = contract(state, work, spec)
    assert entry.id == "i8_dot4" and g.stride == 12 and not g.private
    from tvm.flex.dispatch import Resources

    ex = fc.extract(
        mod,
        target,
        per_call={"call0": [fc.Implementation(crt=spec)]},
        resources=Resources("crt", 1, 0),
        numerical="signed-int8-acc32",
        toolchain="cc",
        protocol="portable-test",
        runtime=relay.backend.Runtime("crt", {"system-lib": True}),
        executor=relay.backend.Executor("aot"),
    )
    (task,) = [t for t in ex.study.tasks if "crt" in t.options]
    result = fc.build_crt_candidate(ex, {"call0": task.id})
    compiled(tmp_path, result, x, x.astype("int32") @ w.astype("int32").T, 0)


@pytest.mark.parametrize(
    "channels,kernel,outputs,rows,width,alignment",
    [
        (3, 3, 16, 1024, 16, 16),
        (64, 3, 64, 64, 16, 16),
        (7, 3, 15, 35, 16, 16),
        (5, 1, 7, 17, 4, 8),
    ],
)
def test_storage_math(channels, kernel, outputs, rows, width, alignment):
    from tvm.flex.dispatch.compiler.crt import Geometry, vector_geometry

    k = channels * kernel * kernel
    base = Geometry(rows, outputs, channels, kernel, kernel, 0, False, k, k, 0, None)
    g = vector_geometry(None, base, "local", "positions", width, alignment)
    assert g.iterations == (rows + width - 1) // width
    assert g.private == width * k + alignment - 1 + width * 4 + alignment - 4
    assert g.weight_shape == (outputs, k)
    if outputs % width == 0:
        g = vector_geometry(None, base, "local", "channels", width, alignment)
        assert g.private == k + alignment - 1 + width * 4 + alignment - 4
        assert g.weight_shape == (outputs // width, k, width, 1)
    else:
        with pytest.raises(ValueError, match="channel"):
            vector_geometry(None, base, "local", "channels", width, alignment)
    with pytest.raises(ValueError, match="local"):
        vector_geometry(None, base, "direct", "positions", width, alignment)
