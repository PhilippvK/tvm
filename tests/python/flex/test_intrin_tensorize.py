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

"""On-demand TIR registration and standalone tile updates through TVM."""

from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
import pytest
import tvm
from tvm import te, tir
from tvm.flex.intrin.artifact import artifact
from tvm.flex.intrin.tensorize import register, tensorized_tile
from tvm.flex.target import resolve

HOST = "-device=flex_cpu -profile=host_scalar -intrinsics=portable_dotp,portable_multi_dotp"
M4 = "-device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp"


def _catalog_modules():
    return {
        name
        for name in tuple(sys.modules)
        if name == "tvm.tir.tensor_intrin" or name.startswith("tvm.tir.tensor_intrin.")
    }


def test_registration_is_local_and_idempotent():
    # Earlier TuneContexts can load the catalog. test_intrin_worker checks a fresh process.
    before = _catalog_modules()
    state = resolve("c " + HOST)
    name = "flex_" + artifact(state, "i8_multi4").key
    with ThreadPoolExecutor(max_workers=4) as pool:
        bindings = list(pool.map(lambda _: register(state, "i8_multi4"), range(6)))
    assert all(b.name == name for b in bindings)
    intrinsic = tir.TensorIntrin.get(name)
    assert intrinsic.desc and intrinsic.impl
    assert _catalog_modules() == before
    # Match the actual cached definition instead of accepting any existing registration.
    tir.TensorIntrin.register(name, intrinsic.desc, intrinsic.desc, override=True)
    try:
        with pytest.raises(ValueError, match="conflicting"):
            register(state, "i8_multi4")
    finally:
        tir.TensorIntrin.register(name, intrinsic.desc, intrinsic.impl, override=True)


@pytest.mark.parametrize("backend", ["c", "llvm"])
@pytest.mark.parametrize("entry", ["i8_dot4", "i8_multi4", "f32_dot4"])
def test_tir_tile(backend, entry, tmp_path):
    target = tvm.target.Target(backend + " " + HOST)
    binding = register(resolve(target), entry)
    mod = tensorized_tile(binding)
    op = binding.kernel.instruction.op
    assert binding.artifact.symbol in mod.script()
    func = tvm.build(mod, target=target)
    if backend == "c":
        assert binding.artifact.source.strip() in func.get_source()
        path = str(tmp_path / "tile.so")
        func.export_library(path, cc="gcc")
        func = tvm.runtime.load_module(path)
    a = np.array([-128, 127, 2, -3], dtype=op.lhs)
    b = np.arange(op.n * op.k, dtype=op.rhs).reshape(op.n, op.k) - 7
    init = np.arange(op.n, dtype=op.accumulator) - 43
    output = tvm.nd.array(init)
    func["flex_tile"](tvm.nd.array(a), tvm.nd.array(b), output)
    np.testing.assert_array_equal(output.numpy(), init + b.astype(op.accumulator) @ a)


def test_dsp_object_contains_smlad(tmp_path):
    target = tvm.target.Target("llvm " + M4)
    binding = register(resolve(target), "arm_dot2")
    built = tvm.build(tensorized_tile(binding), target=target)
    obj = tmp_path / "tile.o"
    built.save(str(obj))
    code = subprocess.check_output(["llvm-objdump-18", "-d", str(obj)], text=True)
    assert "smlad" in code.lower()


def test_ordinary_llvm_import():
    """Unmarked imports retain the original inlining behavior."""
    x = te.placeholder((4,), name="x")
    y = te.compute((4,), lambda i: tir.call_pure_extern("float32", "increment", x[i]))
    schedule = te.create_schedule(y.op)
    code = "define float @increment(float %x) { %y = fadd float %x, 1.0\nret float %y }\n"
    schedule[y].pragma(y.op.axis[0], "import_llvm", code)
    f = tvm.build(schedule, [x, y], "llvm")
    assert "call float @increment" not in f.get_source("ll")
    out = tvm.nd.empty((4,))
    a = np.arange(4, dtype="float32")
    f(tvm.nd.array(a), out)
    np.testing.assert_array_equal(out.numpy(), a + 1)
