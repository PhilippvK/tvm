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

"""Device profiles are immutable and can be copied without their original files."""

from dataclasses import FrozenInstanceError, replace
import json
import os
import subprocess
import sys

import pytest

from tvm.flex.target import (
    EXTENSIONS,
    Board,
    Core,
    CoreGroup,
    Family,
    ISA,
    Memory,
    Profile,
    Runtime,
    Toolchain,
    Vector,
    load_profile,
    profile_names,
)


def test_inventory():
    expected = {
        "portable_scalar",
        "host_scalar",
        "portable_crt",
        "spacemit_k1",
        "banana_pi_f3",
        "muse_pi_pro",
        "cortex_m4",
        "cortex_m7",
        "esp32_c3",
        "esp32_p4",
        "cv32e40p_verilator",
        "cv32e40p_fpga",
        "vicuna2_verilator",
        "vicuna2_fpga",
    }
    assert expected <= set(profile_names())
    assert {
        "rvv",
        "rvv_dotp",
        "ime1",
        "ime2",
        "pie",
        "pie_hwloop",
        "corev_packed",
        "corev_postinc",
        "corev_hwloop",
        "packed_dotp",
        "mve",
        "sve",
    } <= set(EXTENSIONS)
    for name in profile_names():
        profile = load_profile(name)
        assert profile.name == name and profile.version == 1
        assert profile.provenance and profile.evidence == "described"
        assert Profile.from_json(profile.to_json()) == profile
        assert len(profile.digest) == 64
    k1 = load_profile("spacemit_k1")
    assert k1.core.count == 8 and k1.core.isa.xlen == 64
    assert k1.core.groups[0].count == 4 and k1.core.groups[0].cpu_ids is None
    assert {f.name for f in k1.families} == {"rvv", "ime1"}
    assert "ime2" not in k1.core.isa.extensions
    assert load_profile("cortex_m4").core.isa.vector is None
    assert "pie" not in load_profile("esp32_c3").core.isa.extensions
    assert load_profile("vicuna2_verilator").board.platform == "verilator"
    assert load_profile("vicuna2_fpga").board.platform == "fpga"
    assert load_profile("vicuna2_fpga").incomplete
    with pytest.raises(FrozenInstanceError):
        k1.core.count = 4


def test_new_profile_and_digest(tmp_path):
    profile = Profile(
        "lab_mve",
        Core(
            "m55", ISA("arm", 32, "little", extensions=("mve",), vector=Vector("fixed", 128, 128))
        ),
        Board(
            "lab", "fpga", memory=(Memory("sram", 16384, 16, 0), Memory("flash", 32768, 4, 0x10000))
        ),
        Toolchain(("c",), mtriple="thumbv8.1m.main-none-eabi"),
        (Runtime("crt"),),
        families=(Family("mve", ("mve",)),),
        provenance="test fixture",
    )
    a = tmp_path / "a.json"
    b = tmp_path / "moved.json"
    a.write_text(json.dumps(profile.to_dict(), indent=4))
    b.write_text(profile.to_json())
    assert load_profile(a) == load_profile(str(b)) == profile
    assert replace(profile, name="lab_v2").digest != profile.digest
    assert profile.digest == load_profile(b).digest
    with pytest.raises(ValueError, match="profile"):
        load_profile("not_installed")
    with pytest.raises(ValueError, match="duplicate"):
        Profile.from_json('{"version":1,"version":2}')
    with pytest.raises(ValueError, match="version"):
        Profile.from_json("{}")


@pytest.mark.parametrize(
    "path,value,reason",
    [
        (("version",), 2, "version"),
        (("version",), True, "version"),
        (("extra",), True, "extra"),
        (("name",), "../file", "name"),
        (("core", "count"), 0, "count"),
        (("core", "count"), True, "count"),
        (("core", "isa", "xlen"), 16, "xlen"),
        (("core", "isa", "endian"), "maybe", "endian"),
        (("core", "isa", "extensions"), ["rvv", "rvv"], "duplicate"),
        (("core", "isa", "extensions"), ["rvv_dotp"], "rvv"),
        (("core", "isa", "extensions"), ["mve"], "mve"),
        (("core", "isa", "extensions"), ["unknown"], "extension"),
        (("core", "groups", 0, "count"), 9, "count"),
        (("core", "groups", 0, "cpu_ids"), [0, 0, 1, 2], "cpu_ids"),
        (("core", "groups", 0, "cpu_ids"), [0, 1], "cpu_ids"),
        (("core", "groups", 0, "name"), "all", "all"),
        (("families", 0, "group"), "missing", "group"),
        (("families", 0, "requires"), ["ime1", "ime2"], "ime2"),
        (("runtimes", 0, "mode"), "invalid", "mode"),
        (("toolchain", "mtriple"), "thumbv7em-none-eabi", "mtriple"),
        (("board", "platform"), "invalid", "platform"),
    ],
)
def test_bad_description(path, value, reason):
    raw = load_profile("spacemit_k1").to_dict()
    field = raw
    for part in path[:-1]:
        field = field[part]
    field[path[-1]] = value
    with pytest.raises(ValueError, match=reason):
        Profile.from_json(json.dumps(raw))


def test_memory_groups_vectors_and_runtime_validation():
    with pytest.raises(ValueError, match="alignment"):
        Memory("ram", 4096, 3)
    with pytest.raises(ValueError, match="size"):
        Memory("ram", -1)
    with pytest.raises(ValueError, match="address"):
        Memory("ram", 8192, 16, 7)
    with pytest.raises(ValueError, match="overlap"):
        Board("test", "board", memory=(Memory("a", 4096, 1, 0), Memory("b", 4096, 1, 2048)))
    with pytest.raises(ValueError, match="fixed"):
        Vector("fixed", 128, 256)
    with pytest.raises(ValueError, match="bits"):
        Vector("scalable", 512, 128)
    with pytest.raises(ValueError, match="vector"):
        ISA("riscv", 64, "little", extensions=("rvv",))
    with pytest.raises(ValueError, match="thread"):
        Runtime("crt", "thread_pool")
    with pytest.raises(ValueError, match="overlap"):
        Core(
            "test",
            ISA("riscv", 32, "little"),
            count=4,
            groups=(CoreGroup("a", 2, (1, 2)), CoreGroup("b", 2, (2, 3))),
        )
    with pytest.raises(ValueError, match="cpu_ids"):
        Core(
            "test",
            ISA("riscv", 64, "little"),
            count=4,
            cpu_ids=(0, 1, 2, 3),
            groups=(CoreGroup("a", 2, (2, 4)),),
        )
    with pytest.raises(ValueError, match="duplicate"):
        replace(load_profile("spacemit_k1"), runtimes=(Runtime("cpp"), Runtime("cpp")))


def test_fresh_processes():
    code = """
import sys
from tvm.flex.target import load_profile
print(load_profile('muse_pi_pro').digest)
assert 'tvm.flex.workload' not in sys.modules
assert 'tvm.driver.tvmc' not in sys.modules
assert 'tvm.tir.tensor_intrin' not in sys.modules
"""
    for seed in ("13", "89"):
        out = subprocess.check_output(
            [sys.executable, "-c", code], text=True, env=dict(os.environ, PYTHONHASHSEED=seed)
        )
        assert out.strip() == load_profile("muse_pi_pro").digest
