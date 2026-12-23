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

"""Replay a moved, generated catalog in a fresh compiler or tuning worker."""

from dataclasses import replace
import json
import subprocess
import sys

import pytest
import tvm
from tvm.flex.intrin import Catalog, Codegen, builtin_catalog
from tvm.flex.intrin.tensorize import register
from tvm.flex.target import load_profile, resolve


WORKER = """
import sys
import numpy as np
import tvm
from tvm import relay, tir
from tvm.flex.target import resolve
spec, name, key, integrity = sys.argv[1:]
state = resolve(spec)
assert "tvm.flex.intrin.tensorize" not in sys.modules
assert "tvm.flex.intrin.artifact" not in sys.modules
assert "tvm.tir.tensor_intrin" not in sys.modules
assert tir.TensorIntrin.get(name,allow_missing=True) is None
from tvm.flex.intrin.tensorize import register
binding=register(state,"local_pair")
assert name == binding.name
assert binding.artifact.key == key and binding.artifact.integrity == integrity
assert tir.TensorIntrin.get(name).impl is not None
assert "tvm.tir.tensor_intrin" not in sys.modules
x=relay.var("x",shape=(3,16),dtype="int8")
w=relay.const(np.arange(64,dtype="int8").reshape(4,16))
mod=tvm.IRModule.from_expr(relay.nn.dense(x,w,out_dtype="int32"))
factory=relay.build(mod,target=spec)
assert "flex_packed_dense" in factory.get_graph_json()
if state.kind=="llvm":
    from tvm.contrib import graph_executor
    graph=graph_executor.GraphModule(factory["default"](tvm.cpu(0)))
    a=np.arange(48,dtype="int8").reshape(3,16)
    graph.run(x=a)
    np.testing.assert_array_equal(graph.get_output(0).numpy(),a.astype("int32") @ w.data.numpy().T)
else:
    assert binding.artifact.symbol in factory.get_lib().get_source()
"""


@pytest.mark.parametrize("backend", ["c", "llvm"])
def test_worker_replay(tmp_path, backend):
    default = builtin_catalog().get("i8_multi4")
    tile = replace(default.instruction, op=replace(default.instruction.op, n=2, k=8))
    kernel = replace(
        default, id="local_pair", instruction=tile, options=Codegen(explicit_unroll=True)
    )
    root = tmp_path / "local"
    root.mkdir()
    manifest = root / "catalog.json"
    manifest.write_text(Catalog((kernel,)).to_json())
    profile = root / "profile.json"
    profile.write_text(
        json.dumps(
            {**load_profile("host_scalar").to_dict(), "version": 2, "catalog": manifest.name}
        )
    )
    spec = f"{backend} -device=flex_cpu -profile={profile} -intrinsics=portable_multi_dotp"
    original = tvm.target.Target(spec)
    state = resolve(original)
    binding = register(state, kernel.id)
    snapshot = str(original)
    assert str(root) not in snapshot
    manifest.write_text(Catalog((replace(kernel, options=Codegen(inline="never")),)).to_json())
    other = register(resolve(spec), kernel.id)
    assert other.name != binding.name and other.artifact.key != binding.artifact.key
    root.rename(tmp_path / "moved")
    assert resolve(snapshot) == state
    subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER,
            snapshot,
            binding.name,
            binding.artifact.key,
            binding.artifact.integrity,
        ],
        check=True,
        timeout=60,
        cwd=tmp_path,
    )
