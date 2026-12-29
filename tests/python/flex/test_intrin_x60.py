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

"""Check the shape/ABI contract and actual machine instructions of X60 microkernels."""

import re
import shutil
import subprocess

import pytest

from leaf_fixtures import x60


def test_native_word_and_layout():
    # The leaf verified with every single-hot pair on the Muse in Stage 8G.
    assert x60.vmadot(8, 0, 4) == 0xE240342B
    for args in [(31, 0, 4), (1, 3, 2), (4, 5, 0), (0, 32, 1), (4, -1, 7)]:
        with pytest.raises(ValueError):
            x60.vmadot(*args)
    assert x60.Panel("ime1", 8, 16, 2).step == 8
    assert x60.Panel("rvv", 4, 32, 4).step == 1
    assert x60.Panel("ime1", 4, 4, 1).symbol != x60.Panel("ime1", 4, 4, 2).symbol


@pytest.mark.parametrize(
    "spec",
    [
        ("ime2", 4, 4, 1),
        ("ime1", 4, 4, 0),
        ("ime1", 4, 4, True),
        ("ime1", 8, 32, 1),
        ("ime1", 4, 4, 3),
        ("rvv", 8, 32, 1),
        ("rvv", 1, 4, 4),
        ("rvv", 2, 3, 2),
        ("rvv", 1, 16, -1),
        ("rvv", 0, 16, 2),
    ],
)
def test_bad_panel(spec):
    with pytest.raises(ValueError):
        x60.Panel(*spec)


def test_shapes_reject_tails():
    a = x60.Panel("ime1", 8, 16, 2)
    assert a.fits(16, 16, 32)
    assert not any(a.fits(*dims) for dims in [(8, 16, 8), (9, 16, 32), (8, 17, 32), (8, 16, 0)])
    assert x60.Panel("rvv", 2, 64, 4).fits(8, 128, 12)


@pytest.mark.parametrize(
    "config",
    [
        ("ime1", 4, 4, 1),
        ("ime1", 8, 8, 2),
        ("ime1", 8, 16, 1),
        ("ime1", 8, 16, 2),
        ("rvv", 1, 8, 1),
        ("rvv", 8, 16, 4),
        ("rvv", 4, 32, 8),
        ("rvv", 2, 64, 4),
    ],
)
def test_cross_assembly(tmp_path, config):
    if not shutil.which(x60._llvm_tool("clang")) or not shutil.which(
        x60._llvm_tool("llvm-objdump")
    ):
        pytest.skip("RISC-V cross assembler checks require LLVM tools")
    p = x60.Panel(*config)
    b = x60.assemble([p])
    assert b == x60.assemble([p]) and b[:4] == b"\x7fELF"
    obj = tmp_path / "test.o"
    obj.write_bytes(b)
    dis = subprocess.check_output(
        [x60._llvm_tool("llvm-objdump"), "-d", "--mattr=+v", "--no-show-raw-insn", str(obj)],
        text=True,
    )
    body = dis.split(f"<{p.symbol}>:")[1].split("ret")[0]
    assert not re.search(r"\b(?:jal|jalr|call|sp)\b", body)
    if p.family == "ime1":
        assert body.count("<unknown>") == p.m * p.n * p.unroll // 16
        assert "<" + p.pack_symbol + ">:" in dis
        assert "vwmacc" not in body
    else:
        assert body.count("vwmacc.vx") == p.m * p.unroll
        assert body.count("vle8.v") == p.unroll and body.count("vsext.vf2") == p.unroll
        assert "vlse8.v" not in body
    assert "vle32.v" not in body
