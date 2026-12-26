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

"""AOT storage declarations and constant descriptors must not depend on object addresses."""
import re
import tarfile

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.micro import export_model_library_format


def _build_sources(path, packed, linked):
    # Reconstruct the IR each time. Use several same-sized temporaries, shared
    # intermediates, a repeated constant and distinct constant payloads.
    shape = (5, 7)
    x = relay.var("x", shape=shape, dtype="float32")
    data = np.arange(35, dtype="float32").reshape(shape)
    weights = [relay.const(data + offset) for offset in range(4)]
    y = relay.add(x, weights[0])
    left = relay.multiply(y, weights[1])
    right = relay.add(y, weights[2])
    z = relay.multiply(relay.add(left, right), weights[3])
    mod = tvm.IRModule.from_expr(relay.add(z, weights[0]))
    executor = relay.backend.Executor(
        "aot", {"interface-api": "packed" if packed else "c", "unpacked-api": not packed}
    )
    runtime = relay.backend.Runtime("crt", {"system-lib": True})
    with tvm.transform.PassContext(
        opt_level=0,
        config={
            "tir.usmp.enable": True,
            "tir.disable_vectorize": True,
            "relay.FuseOps.link_params": linked,
        },
    ):
        factory = relay.build(mod, target="c", executor=executor, runtime=runtime)
    export_model_library_format(factory, str(path))
    with tarfile.open(path) as model:
        return {
            p: model.extractfile(p).read().decode()
            for p in model.getnames()
            if "codegen/host/src/" in p and p.endswith(".c")
        }


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("linked", [True, False])
def test_repeated_builds_emit_same_sources(tmp_path, packed, linked):
    expected = _build_sources(tmp_path / "first.tar", packed, linked)
    combined = "\n".join(expected.values())
    assert len(set(re.findall(r"\bsid_\d+_let\b", combined))) >= 3
    assert len(set(re.findall(r"\b(?:fused_)?constant(?:_\d+)?_let\b", combined))) == 4
    for i in range(3):
        current = _build_sources(tmp_path / f"again{i}.tar", packed, linked)
        assert current.keys() == expected.keys()
        for filename, code in current.items():
            assert code == expected[filename], filename
