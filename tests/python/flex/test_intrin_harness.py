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

"""Direct kernel and TIR tile checks, including guards and signed halfword packing."""

import ctypes
import subprocess
import numpy as np
import pytest
from tvm.flex.intrin import harness
from tvm.flex.intrin.artifact import artifact
from tvm.flex.target import resolve

HOST = "-device=flex_cpu -profile=host_scalar -intrinsics=portable_dotp,portable_multi_dotp"


@pytest.mark.parametrize("backend", ["c", "llvm"])
@pytest.mark.parametrize("entry", ["i8_dot4", "i8_multi4", "f32_dot4"])
def test_standalone(backend, entry):
    target = backend + " " + HOST
    result = harness.check_tile(target, entry)
    op = resolve(target).profile.catalog.get(entry).instruction.op
    assert result.dtype == op.accumulator and result.shape == (op.n,)


@pytest.mark.parametrize("kind", ["guard", "input"])
def test_detect_corruption(monkeypatch, kind):
    run = harness.build_kernel

    def inject(*args, **kwargs):
        original = run(*args, **kwargs)

        def corrupt(a, b, acc):
            original(a, b, acc)
            if kind == "input":
                a[0] = 1
            else:
                # The harness owns a trailing canary within this allocation.
                ctypes.c_uint8.from_address(acc.ctypes.data + acc.nbytes).value = 0

        return corrupt

    monkeypatch.setattr(harness, "build_kernel", inject)
    with pytest.raises(AssertionError, match=kind):
        harness.check_tile("c " + HOST, "i8_multi4")


def test_only_host_execution():
    with pytest.raises(ValueError, match="host"):
        harness.check_tile(
            "llvm -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp", "arm_dot2"
        )


def test_smlad_host_equivalent(tmp_path):
    """Replace only the target builtin. Test the actual generated lane assembly on the host."""
    state = resolve("c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp")
    imported = artifact(state, "arm_dot2")
    source = (
        """
#include <stdint.h>
static int32_t signed16(uint32_t v) {
  return (int32_t)((v & 65535u) ^ 32768u) - 32768;
}
static int32_t emulate(uint32_t a, uint32_t b, int32_t z) {
  return z + signed16(a) * signed16(b) + signed16(a >> 16) * signed16(b >> 16);
}
#define __builtin_arm_smlad emulate
"""
        + imported.source
        + """
int main(void) {
  int8_t v[] = {-128, -127, -1, 0, 1, 126, 127};
  for (int i = 0; i < 7; ++i)
    for (int j = 0; j < 7; ++j)
      for (int k = 0; k < 7; ++k)
        for (int l = 0; l < 7; ++l) {
          int8_t a[] = {v[i], v[j]}, b[] = {v[k], v[l]};
          if (KERNEL(a, b, -5) != -5 + a[0]*b[0] + a[1]*b[1]) return 1;
        }
  return 0;
}
""".replace(
            "KERNEL", imported.symbol
        )
    )
    program = tmp_path / "emulate"
    subprocess.run(
        ["gcc", "-O2", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(program)],
        input=source,
        text=True,
        check=True,
    )
    subprocess.run([str(program)], check=True)


@pytest.mark.parametrize(
    "entry,n,k",
    [("f32_dot4", 1, 1), ("i8_multi4", 2, 1), ("i8_multi4", 3, 5), ("i8_multi4", 4, 32)],
)
def test_generated_sizes(tmp_path, entry, n, k):
    import json
    from dataclasses import replace
    from tvm.flex.intrin import builtin_catalog, Catalog, Codegen
    from tvm.flex.target import load_profile

    base = builtin_catalog().get(entry)
    tile = replace(base.instruction, op=replace(base.instruction.op, n=n, k=k))
    options = Codegen(vectorize=4, unroll=2, interleave=2) if k == 32 else Codegen()
    kernel = replace(base, instruction=tile, options=options)
    path = tmp_path / "local.json"
    path.write_text(
        json.dumps(
            {
                **load_profile("host_scalar").to_dict(),
                "version": 2,
                "catalog": Catalog((kernel,)).to_dict(),
            }
        )
    )
    target = f"llvm -device=flex_cpu -profile={path} -intrinsics={kernel.family}"
    assert harness.check_tile(target, entry).shape == (n,)


def test_harness_contract():
    with pytest.raises(ValueError, match="catalog"):
        harness.check_tile("c -device=flex_cpu -profile=host_scalar", "i8_dot4")
    run = harness.build_kernel("c " + HOST, "f32_dot4")
    a = np.full((4,), 0.5, dtype="float32")
    b = np.full((1, 4), 2, dtype="float32")
    for invalid in (a[:1], np.zeros(1, "int32"), np.zeros(4, "float32")):
        with pytest.raises(ValueError, match="accumulator"):
            run(a, b, invalid)
    acc = np.full(1, 0.5, "float32")
    run(a, b, acc)
    run(a, b, acc)
    np.testing.assert_array_equal(acc, [8.5])
