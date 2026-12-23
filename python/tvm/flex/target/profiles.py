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

"""Conservative starting profiles. Platform-dependent limits stay unspecified."""

from pathlib import Path
from types import MappingProxyType

from .model import Board, Core, CoreGroup, Family, ISA, Profile, Runtime, Toolchain, Vector


def _scalar(name, arch, modes):
    host = arch == "native"
    return Profile(
        name,
        Core(arch, ISA(arch), count=None),
        Board(name, "host" if host else "portable"),
        Toolchain(),
        modes,
        families=(Family("portable_dotp", ()), Family("portable_multi_dotp", ())),
        provenance="FLEX scalar compiler control",
    )


def _micro(name, core, isa, tools, platform="board", families=(), incomplete=()):
    return Profile(
        name,
        Core(core, isa),
        Board(name, platform),
        tools,
        (Runtime("crt"),),
        families=tuple(Family(f, (f,)) for f in families),
        provenance="FLEX single-core CRT configuration template",
        incomplete=("memory and toolchain limits", *incomplete),
    )


def _k1(name):
    isa = ISA("riscv", 64, "little", ("rvv", "ime1"), Vector("scalable"))
    return Profile(
        name,
        Core("x60", isa, count=8, groups=(CoreGroup("ime", 4),)),
        Board(name, "board"),
        Toolchain(mtriple="riscv64-unknown-linux-gnu"),
        (Runtime("cpp", "thread_pool", affinity=True),),
        families=(Family("ime1", ("ime1",), "ime"), Family("rvv", ("rvv",))),
        provenance="FLEX requested K1 execution policy",
        incomplete=("physical CPU IDs and runtime pinning", "vector length", "memory limits"),
    )


def _templates():
    cpp = Runtime("cpp", "thread_pool")
    crt = Runtime("crt")
    yield _scalar("portable_scalar", "portable", (cpp, crt))
    yield _scalar("portable_crt", "portable", (crt,))
    yield _scalar("host_scalar", "native", (cpp,))
    for name in ("spacemit_k1", "banana_pi_f3", "muse_pi_pro"):
        yield _k1(name)
    for model in ("m4", "m7"):
        name = f"cortex_{model}"
        yield _micro(
            name,
            name,
            ISA("arm", 32, "little", ("packed_dotp",)),
            Toolchain(mtriple="thumbv7em-none-eabi", mcpu=f"cortex-{model}"),
            families=("packed_dotp",),
        )
    rv32 = Toolchain(mtriple="riscv32-unknown-elf", mcpu="generic-rv32")
    yield _micro("esp32_c3", "esp32_c3", ISA("riscv", 32, "little"), rv32)
    yield _micro(
        "esp32_p4",
        "esp32_p4",
        ISA("riscv", 32, "little", ("pie", "pie_hwloop")),
        rv32,
        families=("pie",),
        incomplete=("multicore runtime integration",),
    )
    for platform in ("verilator", "fpga"):
        yield _micro(
            f"cv32e40p_{platform}",
            "cv32e40p",
            ISA("riscv", 32, "little", ("corev_packed", "corev_hwloop", "corev_postinc")),
            rv32,
            platform,
            ("corev_packed",),
            ("configured Core-V extension set",),
        )
        yield _micro(
            f"vicuna2_{platform}",
            "vicuna2",
            ISA("riscv", 32, "little"),
            rv32,
            platform,
            incomplete=("configured VProc vector ISA and length",),
        )


_PROFILES = MappingProxyType({p.name: p for p in _templates()})


def profile_names():
    """Return all packaged profile names in deterministic order."""
    return tuple(sorted(_PROFILES))


def load_profile(reference):
    """Load a packaged name or local JSON file. Never import modules named by a profile."""
    if isinstance(reference, Profile):
        return reference
    if isinstance(reference, str) and reference in _PROFILES:
        return _PROFILES[reference]
    path = Path(reference)
    if path.suffix != ".json" or not path.is_file():
        raise ValueError(f"unknown FLEX profile {reference!r}")
    try:
        return Profile.from_json(path.read_text(encoding="utf-8"), base_dir=path.parent)
    except (OSError, ValueError) as err:
        raise ValueError(f"invalid profile {reference!r}: {err}") from err
