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

"""The vendor object and grouped execution must stay disabled without evidence."""

from dataclasses import replace

import pytest

from tvm.flex.intrin import builtin_catalog
from tvm.flex.intrin.packing import pack_weight, unpack_weight
from tvm.flex.intrin.match import implementation_checks
from tvm.flex.intrin.artifact import artifact
from tvm.flex.target import resolve

BASE = (
    "llvm -device=flex_cpu -profile=muse_pi_pro -num-cores=8 "
    "-mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v -opt-level=1"
)
TARGET = BASE + " -intrinsics=ime1,rvv"
KERNEL = "ime1_i8_4x4x8"


def test_matrix_contract_and_packing():
    import numpy as np

    entry = builtin_catalog().get(KERNEL)
    op = entry.instruction.op
    assert (op.kind, op.m, op.n, op.k) == ("gemm", 4, 4, 8)
    assert entry.abi.order == ("a", "b", "acc", "lda", "ldc")
    assert entry.instruction.layout.strides == "strided"
    assert not list(implementation_checks(entry))
    for attr in ("m", "n", "k"):
        wrong = replace(op, **{attr: 2})
        assert list(
            implementation_checks(replace(entry, instruction=replace(entry.instruction, op=wrong)))
        )
    w = np.arange(64 * 128).astype("int8").reshape(64, 128)
    p = pack_weight(w, entry)
    assert p.shape == (16, 16, 4, 8) and p.nbytes == w.nbytes
    np.testing.assert_array_equal(p[3, 5], w[12:16, 40:48])
    np.testing.assert_array_equal(unpack_weight(p, entry), w)
    with pytest.raises(ValueError, match="incomplete"):
        pack_weight(w[:63], entry)


def test_no_implicit_ime():
    for s in (TARGET, TARGET.replace("cores=8", "cores=1")):
        state = resolve(s)
        assert "ime1" not in state.enabled
        assert "affinity" in state.unavailable["ime1"]
        with pytest.raises(ValueError, match="affinity"):
            artifact(state, KERNEL)


def test_native_object_rejects_missing_or_substituted_code():
    from tvm.flex.intrin import ime1

    assert "vmadot v8, v0, v4" in ime1.assembly()
    assert ".word" not in ime1.assembly()
    for data in (b"", b"\x7fELF", b"\x7fELF" + bytes(500)):
        with pytest.raises(ValueError, match="object"):
            ime1.object_digest(data)


def test_strided_adapter_on_noncompact_storage(tmp_path):
    """Emulate just the external leaf to check row gathers and scatter canaries."""
    import shutil
    import subprocess
    from tvm.flex.intrin.ime1 import SYMBOL
    from tvm.flex.intrin.source import source_code

    if not shutil.which("cc"):
        pytest.skip("needs a C compiler")
    wrapper = source_code(builtin_catalog().get(KERNEL), "tile", external=True)
    source = (
        wrapper
        + """
void NATIVE(const int8_t *a, const int8_t *b, int32_t *c) {
  for (int i=0;i<4;i++)
    for (int j=0;j<4;j++)
      for (int k=0;k<8;k++)
        c[4*i+j] += (int32_t)a[8*i+k]*b[8*j+k];
}

int main(void) {
  int8_t a[4*19], b[4*8];
  int32_t out[4*13];
  for(int p=0;p<4*19;p++) a[p]=p-35;
  for(int p=0;p<32;p++) b[p]=17-3*p;
  for(int p=0;p<4*13;p++) out[p]=97+p;
  tile(a+3,b,out+2,19,13);
  for(int p=0;p<4*13;p++){
    int j=p%13-2;
    int64_t ref=97+p;
    if(j>=0 && j<4)
      for(int k=0;k<8;k++)
        ref+=(int64_t)a[3+19*(p/13)+k]*b[8*j+k];
    if(ref!=out[p])return 1;
  }
  return 0;
}
""".replace(
            "NATIVE", SYMBOL
        )
    )
    exe = tmp_path / "test"
    subprocess.run(
        ["cc", "-Wall", "-Werror", "-O2", "-x", "c", "-", "-o", str(exe)],
        text=True,
        input=source,
        check=True,
    )
    subprocess.run([str(exe)], check=True)
