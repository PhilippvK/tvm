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

"""Exact QACC loop ownership, software fallback and linked hardware loop layout."""

from dataclasses import replace
import re
import subprocess

import pytest

from leaf_fixtures import pie
from tvm.flex.intrin.artifact import artifact
from tvm.flex.intrin.match import implementation_checks
from tvm.flex.intrin.schema import Kernel
from tvm.flex.target import resolve
from test_intrin_pie_loops import ARCH, GCC, DUMP, target, cross


def entry(k=144, lanes="positions", body=128, limit=4095):
    return pie.qacc(k, lanes, reduction="initialize", loop=pie.loop_parameters("hw", body, limit))


def test_qacc_hwloop_contract():
    hw = entry()
    sw = pie.qacc(144, "positions", reduction="initialize")
    assert sw.id == "pie_i8_qacc_positions_init_k144"
    assert sw.options.loop is None and "pie_hwloop" not in sw.requirements.extensions
    assert hw.id != sw.id and hw.digest != sw.digest
    assert "pie_hwloop" in hw.requirements.extensions
    assert hw == Kernel.from_json(hw.to_json())
    assert not list(implementation_checks(hw))
    assert list(implementation_checks(replace(hw, requirements=sw.requirements)))
    assert list(implementation_checks(replace(hw, options=sw.options)))
    with pytest.raises(ValueError, match="short"):
        entry(9)
    with pytest.raises(ValueError, match="limit"):
        entry(limit=16)
    with pytest.raises(ValueError, match="loop"):
        pie.qacc(64, "positions", loop="hw")
    assert not list(implementation_checks(entry(limit=17)))


def build(tmp_path, kernel, *, flags=True, policy=True):
    source = artifact(resolve(target(tmp_path, [kernel])), kernel.id)
    c = source.source + f"\nvoid run(int8_t*a,int8_t*b,int32_t*c){{ {source.symbol}(a,b,c); }}\n"
    path = tmp_path / "test.elf"
    opts = (
        ["-DTVM_FLEX_PIE_HWLOOP_ENTER()=((void)0)", "-DTVM_FLEX_PIE_HWLOOP_LEAVE()=((void)0)"]
        if policy
        else []
    )
    arch = ARCH + ("_xesploop" if flags else "") + "_xespv2p1"
    result = subprocess.run(
        [
            GCC,
            "-march=" + arch,
            "-O2",
            "-mabi=ilp32f",
            "-ffreestanding",
            "-nostdlib",
            "-Wl,-e,run",
            *opts,
            "-x",
            "c",
            "-",
            "-o",
            str(path),
        ],
        input=c,
        capture_output=True,
        text=True,
        check=False,
    )
    if not flags or not policy:
        assert result.returncode
        return result.stderr
    assert not result.returncode, result.stderr
    return subprocess.check_output([DUMP, "-d", str(path)], text=True)


@cross
def test_requires_loop_ownership(tmp_path):
    assert "HWLOOP" in build(tmp_path, entry(), policy=False)
    assert "xesploop" in build(tmp_path, entry(), flags=False)


@cross
@pytest.mark.parametrize("lanes", ["positions", "channels"])
@pytest.mark.parametrize(
    "body,k", [(32, 11), (64, 19), (128, 34), (128, 144), (256, 288), (512, 576)]
)
def test_linked_hwloop(tmp_path, lanes, body, k):
    asm = build(tmp_path, entry(k, lanes, body))
    assert asm.count("esp.lp.setup") == 1 and "esp.ld.qacc" not in asm
    words = {
        int(pc, 16): (code, text)
        for pc, code, text in re.findall(r"^\s*([0-9a-f]+):\s+([0-9a-f]+)[ \t]+(\S.*)$", asm, re.M)
    }
    (setup,) = [p for p, (_, t) in words.items() if t.startswith("esp.lp.setup")]
    reg, end = re.search(r"0,(\w+),\d+\s+# ([a-f0-9]+)", words[setup][1]).groups()
    end = int(end, 16)
    assert setup % 4 == 0 and end % 4 == 0 and end - setup >= 24 and end - setup <= 8188
    assert all(len(words[i][0]) == 8 for i in range(setup, end + 1, 4))
    assert words[end][1].strip() == "nop"
    count, tail = divmod(k - 2, body // 16)
    assert re.search(rf"\bli\s+{reg},{count}\b", asm)
    assert reg not in ("t3", "t4", "t5", "t6")
    ops = [words[i][1].split()[0] for i in range(setup + 4, end + 1, 4)]
    steps = ["esp.vmulas.s8.qacc.ld.ip", "esp.vldbc.8.xp"] * (body // 16)
    assert ops[: len(steps)] == steps and set(ops[len(steps) :]) == {"nop"}
    assert asm.count("esp.vmulas.s8.qacc.ld.ip") == body // 16 + tail
    assert asm.count("esp.vldbc.8.xp") == body // 16 + tail + 2
    assert asm.count("esp.st.qacc.") == 4
