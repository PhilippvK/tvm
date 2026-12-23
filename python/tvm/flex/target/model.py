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

"""Versioned, immutable hardware, toolchain and execution descriptions for FLEX."""

from dataclasses import dataclass
import hashlib
import json
import re
from types import MappingProxyType
from typing import Optional, Tuple

from .._schema import _Node, _convert, _unique_pairs

VERSION = 1
# Includes widened scalar intermediates required by TFLite global averaging.
_DTYPES = ("int8", "uint8", "int16", "uint16", "int32", "int64", "float32")


@dataclass(frozen=True)
class Extension:
    """Architectural prerequisites for built-in ISA capabilities."""

    arch: str
    xlen: Optional[int] = None
    requires: Tuple[str, ...] = ()
    vector: bool = False


EXTENSIONS = MappingProxyType(
    {
        "rvv": Extension("riscv", vector=True),  # Version 1.0.
        "rvv_dotp": Extension("riscv", requires=("rvv",), vector=True),
        "ime1": Extension("riscv", 64),
        "ime2": Extension("riscv", 64),
        "pie": Extension("riscv", 32),
        "pie_hwloop": Extension("riscv", 32, ("pie",)),
        "corev_packed": Extension("riscv", 32),
        "corev_hwloop": Extension("riscv", 32),
        "corev_postinc": Extension("riscv", 32),
        "packed_dotp": Extension("arm", 32),
        "mve": Extension("arm", 32, vector=True),
        "sve": Extension("arm", 64, vector=True),
    }
)


def _name(value):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise ValueError(f"invalid name {value!r}")


def _unique(values, field):
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate entry in {field}")


def _dtypes(values):
    _unique(values, "dtypes")
    if not values or set(values).difference(_DTYPES):
        raise ValueError(f"unsupported dtypes {values}")


@dataclass(frozen=True)
class Vector(_Node):
    """Fixed width or scalable register bounds in bits. None is unknown."""

    kind: str
    min_bits: Optional[int] = None
    max_bits: Optional[int] = None
    dtypes: Tuple[str, ...] = ()

    def _check(self):
        if self.kind not in ("fixed", "scalable"):
            raise ValueError("vector kind must be fixed or scalable")
        for width in (self.min_bits, self.max_bits):
            if width is not None and (width <= 0 or width % 8):
                raise ValueError("vector bits must be positive multiples of eight")
        if self.kind == "fixed" and (self.min_bits is None or self.min_bits != self.max_bits):
            raise ValueError("fixed vector width requires equal bounds")
        if (
            self.max_bits is not None
            and self.min_bits is not None
            and self.min_bits > self.max_bits
        ):
            raise ValueError("min_bits exceeds max_bits")
        if self.dtypes:
            _dtypes(self.dtypes)


@dataclass(frozen=True)
class ISA(_Node):
    arch: str
    xlen: Optional[int] = None
    endian: Optional[str] = None
    extensions: Tuple[str, ...] = ()
    vector: Optional[Vector] = None
    scalar_dtypes: Tuple[str, ...] = _DTYPES

    def _check(self):
        if self.arch not in ("native", "portable", "riscv", "arm", "x86"):
            raise ValueError("unknown ISA arch")
        if self.xlen not in (32, 64) and (
            self.xlen is not None or self.arch not in ("native", "portable")
        ):
            raise ValueError("xlen must be 32 or 64")
        if self.endian not in ("little", "big", None):
            raise ValueError("invalid endian")
        _dtypes(self.scalar_dtypes)
        _unique(self.extensions, "extensions")
        for name in self.extensions:
            spec = EXTENSIONS.get(name)
            if spec is None:
                # Vendor extensions can be described without registering executable code.
                if name.startswith("x_") and len(name) > 2:
                    _name(name)
                    continue
                raise ValueError(f"unknown extension {name!r}")
            if spec.arch != self.arch or spec.xlen not in (self.xlen, None):
                raise ValueError(f"extension {name} conflicts with arch or xlen")
            for required in spec.requires:
                if required not in self.extensions:
                    raise ValueError(f"{name} requires {required}")
            if spec.vector and self.vector is None:
                raise ValueError(f"{name} requires vector parameters")
        if "mve" in self.extensions and (
            self.vector.kind != "fixed" or self.vector.min_bits != 128
        ):
            raise ValueError("mve requires a fixed 128-bit vector")
        if "sve" in self.extensions and self.vector.kind != "scalable":
            raise ValueError("sve requires scalable vectors")


def _ids(count, ids):
    if count is not None and count < 1:
        raise ValueError("core count must be positive")
    if ids is not None:
        _unique(ids, "cpu_ids")
        if len(ids) != count or any(i < 0 for i in ids):
            raise ValueError("cpu_ids must enumerate exactly count nonnegative CPUs")


@dataclass(frozen=True)
class CoreGroup(_Node):
    """Named restricted execution group. Physical IDs require a verified topology."""

    name: str
    count: int
    cpu_ids: Optional[Tuple[int, ...]] = None

    def _check(self):
        _name(self.name)
        if self.name == "all":
            raise ValueError("all is reserved for the complete CPU set")
        _ids(self.count, self.cpu_ids)


@dataclass(frozen=True)
class Core(_Node):
    name: str
    isa: ISA
    count: Optional[int] = 1
    groups: Tuple[CoreGroup, ...] = ()
    cpu_ids: Optional[Tuple[int, ...]] = None

    def _check(self):
        _name(self.name)
        _ids(self.count, self.cpu_ids)
        _unique([g.name for g in self.groups], "groups")
        if self.groups and (self.count is None or sum(g.count for g in self.groups) > self.count):
            raise ValueError("restricted group counts exceed the core count")
        used = set()
        for g in self.groups:
            ids = set(g.cpu_ids or ())
            if self.cpu_ids is not None and not ids.issubset(self.cpu_ids):
                raise ValueError("group cpu_ids fall outside the complete CPU set")
            if used.intersection(ids):
                raise ValueError("restricted core groups must not overlap")
            used.update(ids)


@dataclass(frozen=True)
class Memory(_Node):
    name: str
    size_bytes: Optional[int] = None
    alignment: int = 1
    address: Optional[int] = None

    def _check(self):
        _name(self.name)
        if self.alignment < 1 or self.alignment & (self.alignment - 1):
            raise ValueError("alignment must be a positive power of two")
        if self.address is not None and (self.address < 0 or self.address % self.alignment):
            raise ValueError("invalid or unaligned address")
        if self.size_bytes is not None and self.size_bytes < 1:
            raise ValueError("size_bytes must be positive")


@dataclass(frozen=True)
class Board(_Node):
    name: str
    platform: str
    memory: Tuple[Memory, ...] = ()

    def _check(self):
        _name(self.name)
        if self.platform not in ("host", "board", "portable", "fpga", "verilator"):
            raise ValueError(f"unknown platform {self.platform}")
        _unique([m.name for m in self.memory], "memory")
        ranges = sorted(
            (m.address, m.address + m.size_bytes)
            for m in self.memory
            if m.address is not None and m.size_bytes is not None
        )
        if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
            raise ValueError("memory regions overlap")


@dataclass(frozen=True)
class Runtime(_Node):
    mode: str
    threading: str = "none"
    affinity: bool = False

    def _check(self):
        if self.mode not in ("cpp", "crt"):
            raise ValueError(f"unsupported runtime mode {self.mode}")
        if self.threading not in ("none", "thread_pool", "external") or (
            self.mode == "crt" and self.threading == "thread_pool"
        ):
            raise ValueError(f"invalid threading mode for {self.mode}")


@dataclass(frozen=True)
class Family(_Node):
    """A requested operation family and its ISA and core group requirements."""

    name: str
    requires: Tuple[str, ...]
    group: str = "all"

    def _check(self):
        _name(self.name)
        _unique(self.requires, "requires")
        if self.name in EXTENSIONS and self.name not in self.requires:
            raise ValueError(f"{self.name} requires its named extension")


def check_triple(isa, triple):
    """Reject architecture and width conflicts before a target reaches code generation."""
    if not triple or triple == "default" or isa.arch in ("native", "portable"):
        return
    arch = triple.split("-")[0]
    valid = {
        ("arm", 32): r"(?:arm|thumb)(?:eb)?(?:v[0-9][a-z0-9_.]*)?",
        ("arm", 64): r"(?:aarch64|arm64)(?:_be)?",
        ("riscv", isa.xlen): f"riscv{isa.xlen}",
        ("x86", 32): r"i[3-6]86",
        ("x86", 64): "x86_64",
    }
    if not re.fullmatch(valid[(isa.arch, isa.xlen)], arch):
        raise ValueError(f"mtriple={triple} conflicts with {isa.arch} xlen={isa.xlen}")
    endian = "big" if arch.endswith("_be") or arch.startswith(("armeb", "thumbeb")) else "little"
    if isa.endian and isa.endian != endian:
        raise ValueError(f"mtriple={triple} conflicts with endian={isa.endian}")


def check_mattr(attrs):
    """Check the ordered LLVM feature list after merging target and profile settings."""
    _unique([a[1:] for a in attrs], "mattr")
    if any(not re.fullmatch(r"[+-][a-zA-Z0-9_.-]+", a) for a in attrs):
        raise ValueError(f"invalid mattr {attrs}")


@dataclass(frozen=True)
class Toolchain(_Node):
    kinds: Tuple[str, ...] = ("c", "llvm")
    mtriple: Optional[str] = None
    mcpu: Optional[str] = None
    march: Optional[str] = None
    mabi: Optional[str] = None
    mattr: Tuple[str, ...] = ()
    compiler: Optional[str] = None

    def _check(self):
        _unique(self.kinds, "kinds")
        if not self.kinds or set(self.kinds).difference(("c", "llvm")):
            raise ValueError("toolchain kinds must be c or llvm")
        for key in ("mtriple", "mcpu", "march", "mabi"):
            value = getattr(self, key)
            if value is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*", value):
                raise ValueError(f"invalid toolchain {key}")
        check_mattr(self.mattr)


@dataclass(frozen=True)
class Profile(_Node):
    """Validated profile, independent of file location or active runtime."""

    FORMAT = VERSION
    name: str
    core: Core
    board: Board
    toolchain: Toolchain
    runtimes: Tuple[Runtime, ...]
    families: Tuple[Family, ...] = ()
    provenance: str = ""
    incomplete: Tuple[str, ...] = ()
    evidence: str = "described"
    version: int = VERSION

    @property
    def digest(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    @classmethod
    def from_json(cls, text, *, base_dir=None):
        raw = json.loads(text, object_pairs_hook=_unique_pairs)
        if not isinstance(raw, dict) or "version" not in raw:
            raise ValueError("profile version is required")
        if raw["version"] == 2:
            from .catalog import read_profile

            return read_profile(raw, base_dir)
        return _convert(raw, cls, "profile")

    def _check(self):
        _name(self.name)
        if self.version != self.FORMAT:
            raise ValueError(f"unsupported profile version {self.version}")
        if self.evidence not in ("described", "cross-compiled", "host-executed"):
            raise ValueError("unknown evidence level")
        if not self.runtimes:
            raise ValueError("at least one runtime must be declared")
        _unique([r.mode for r in self.runtimes], "runtime mode")
        _unique([f.name for f in self.families], "families")
        groups = {"all", *(g.name for g in self.core.groups)}
        for family in self.families:
            if family.group not in groups:
                raise ValueError(f"unknown group {family.group}")
            missing = set(family.requires).difference(self.core.isa.extensions)
            if missing:
                raise ValueError(f"{family.name} requires {sorted(missing)}")
        isa = self.core.isa
        check_triple(isa, self.toolchain.mtriple)
        if isa.xlen is not None:
            for region in self.board.memory:
                if (
                    region.address is not None
                    and region.address + (region.size_bytes or 1) > 1 << isa.xlen
                ):
                    raise ValueError("memory address exceeds xlen")
