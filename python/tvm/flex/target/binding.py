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

"""Bind validated profiles to CPU targets at construction. No eager kernel imports."""

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re
from typing import Tuple

from .._schema import _Node
from .model import Profile, Runtime, check_mattr, check_triple
from .profiles import load_profile

_DATA = "flex-profile-data"


@lru_cache(maxsize=128)
def _encode(profile):
    # URL-safe ASCII without '=' survives TVM string export and TVMC tokenization.
    data = base64.urlsafe_b64encode(profile.to_json().encode()).decode().rstrip("=")
    return f"v{profile.version}_" + data


@lru_cache(maxsize=128)
def _decode(value):
    try:
        if value.startswith(("v1_", "v2_")):
            encoded = value[3:]
            data = base64.b64decode(
                encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
            )
            profile = Profile.from_json(data.decode())
            if _encode(profile) == value:
                return profile
    except ValueError as err:
        raise ValueError(f"invalid profile snapshot: {err}") from err
    raise ValueError("invalid or noncanonical profile snapshot")


def _profile(options):
    name = str(options.get("profile", "portable_scalar"))
    if _DATA in options:
        profile = _decode(str(options[_DATA]))
        if profile.name != name:
            raise ValueError(f"profile={name} conflicts with snapshot {profile.name}")
        return profile
    return load_profile(name)


def _strings(values, field):
    if isinstance(values, str) or not all(isinstance(s, str) for s in values):
        raise ValueError(f"{field} must be an array of names")
    items = tuple(map(str, values))
    if len(set(items)) != len(items):
        raise ValueError(f"duplicate entry in {field}")
    return items


def _requests(profile, options):
    names = _strings(options.get("intrinsics", ()), "intrinsics")
    declared = {f.name for f in profile.families}
    for name in names:
        if name not in declared:
            raise ValueError(f"intrinsics={name} is unavailable on profile={profile.name}")
    return names


def _threads(profile, options):
    value = options.get("num-cores", 1)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("num-cores must be an integer")
    limit = profile.core.count
    if value <= 0 or (limit is not None and value > limit):
        raise ValueError(f"num-cores={value} conflicts with profile={profile.name} count={limit}")
    if value > 1 and all(r.threading == "none" for r in profile.runtimes):
        raise ValueError(f"num-cores={value} requires a threaded runtime")
    return value


def _check_machine_options(isa, kind, config):
    triple = str(config.get("mtriple", ""))
    implicit = triple in ("", "default")
    if (kind == "llvm" and implicit and isa.arch not in ("portable", "native")) or (
        isa.arch == "native" and not implicit
    ):
        # LLVM otherwise silently falls back to the host when no triple is specified.
        from tvm.target import codegen

        try:
            native = codegen.llvm_get_system_triple()
        except AttributeError as err:
            raise ValueError("cannot verify native mtriple without LLVM support") from err
        if not implicit and triple != native:
            raise ValueError(f"mtriple={triple} conflicts with native mtriple={native}")
        triple = native
    check_triple(isa, triple)
    if isa.arch == "riscv":
        for field, prefixes in (("march", ("rv32", "rv64")), ("mabi", ("ilp32", "lp64"))):
            value = str(config.get(field, ""))
            other = prefixes[1 if isa.xlen == 32 else 0]
            if value.lower().startswith(other):
                raise ValueError(f"{field}={value} conflicts with riscv xlen={isa.xlen}")


def _check_exact_vlen(isa, attrs, config):
    """Only the deployment may guarantee a fixed RVV VLEN. Zvl is a lower bound."""
    if isa.arch == "riscv":
        for flag in config.get("cl-opt", ()):
            if str(flag).lstrip("-").startswith("riscv-v-vector-bits-"):
                raise ValueError("cl-opt cannot set RVV VLEN, use -flex-rvv-vlen")
    if "flex-rvv-vlen" not in config:
        return
    bits = int(config["flex-rvv-vlen"])
    if bits < 128 or bits > 65536 or bits & (bits - 1):
        raise ValueError("exact RVV VLEN must be a power of two in [128, 65536] bits")
    if (
        isa.arch != "riscv"
        or "rvv" not in isa.extensions
        or "+v" not in attrs
        or any(attr.startswith(("-zve", "-zvl")) or attr in ("-d", "-f") for attr in attrs)
    ):
        raise ValueError("exact RVV VLEN requires an RVV profile and full +v")
    vector = isa.vector
    if (vector.min_bits and bits < vector.min_bits) or (vector.max_bits and bits > vector.max_bits):
        raise ValueError("exact RVV VLEN outside profile vector bounds")
    for attr in attrs:
        if attr.startswith("+zvl"):
            match = re.fullmatch(r"\+zvl([1-9][0-9]{0,4})b", attr)
            lower = int(match[1]) if match else 0
            if lower < 32 or lower & (lower - 1) or bits < lower:
                raise ValueError(f"{attr} conflicts with exact RVV VLEN")
    if int(config.get("vector-width", bits)) != bits:
        raise ValueError("vector-width conflicts with exact RVV VLEN")


def _toolchain(profile, kind, config):
    tool = profile.toolchain
    if kind not in tool.kinds:
        raise ValueError(f"target kind {kind} conflicts with toolchain kinds={tool.kinds}")
    for field in ("mtriple", "mcpu", "march" if kind == "c" else "mabi"):
        required = getattr(tool, field)
        if required is not None:
            if field in config and str(config[field]) != required:
                raise ValueError(
                    f"{field}={config[field]} conflicts with profile {field}={required}"
                )
            config[field] = required
    isa = profile.core.isa
    _check_machine_options(isa, kind, config)
    if kind == "llvm":
        attrs = _strings(config.get("mattr", ()), "mattr")
        combined = tuple(dict.fromkeys((*tool.mattr, *attrs)))
        check_mattr(combined)
        _check_exact_vlen(isa, combined, config)
        for extension, flag in (
            ("rvv", "v"),
            ("mve", "mve"),
            ("sve", "sve"),
            ("packed_dotp", "dsp"),
        ):
            if extension in isa.extensions and "-" + flag in combined:
                raise ValueError(f"mattr=-{flag} conflicts with {extension}")
        if combined:
            config["mattr"] = list(combined)


def bind_config(options):
    """Native CPU parser callback. Resolve profile references before ISA inference."""
    config = {str(k): v for k, v in options.items()}
    keys = _strings(config.get("keys", ()), "keys")
    if keys not in ((), ("flex_cpu",), ("flex_cpu", "cpu")):
        raise ValueError(f"conflicting keys={keys} for -device=flex_cpu")
    profile = _profile(config)
    _toolchain(profile, str(config["kind"]), config)
    requests = _requests(profile, config)
    if _DATA not in config and (requests or profile.version == 2):
        from .catalog import select_catalog

        profile = select_catalog(profile, requests)
    if not requests:
        config.pop("intrinsics", None)
    config["num-cores"] = _threads(profile, config)
    config["profile"] = profile.name
    config[_DATA] = _encode(profile)
    return config


@dataclass(frozen=True)
class Resolution(_Node):
    """Target-specific, data-only request. No kernel family is enabled without an implementation."""

    profile: Profile
    kind: str
    runtime: Runtime
    threads: int
    requested: Tuple[str, ...]
    options: Mapping[str, object]
    enabled: Tuple[str, ...]
    unavailable: Mapping[str, str]

    @property
    def vector_bits(self):
        """Exact vector width requested from the selected code generator, if any."""
        return self.options.get("flex-rvv-vlen")

    @property
    def digest(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def _plain(value):
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (bool, int, float)):
        return value
    return tuple(_plain(v) for v in value)


def resolve(target, *, runtime=None):
    """Resolve a string or CPU Target with its selected cpp or crt runtime.

    Loading a file happens once at target construction. Exported targets carry
    a canonical data snapshot that can be read in independent worker processes.
    """
    from tvm.target import Target

    target = target if isinstance(target, Target) else Target(target)
    options = {str(k): v for k, v in target.attrs.items()}
    if options.get("device") != "flex_cpu" or list(target.keys) != ["flex_cpu", "cpu"]:
        raise ValueError("expected -device=flex_cpu and canonical dispatch keys")
    profile = _profile(options)
    kind = str(target.kind.name)
    mode = profile.runtimes[0].mode if runtime is None else str(getattr(runtime, "name", runtime))
    selected = next((r for r in profile.runtimes if r.mode == mode), None)
    if selected is None:
        raise ValueError(f"runtime={mode} is unavailable on profile={profile.name}")
    threads = _threads(profile, options)
    if threads > 1 and selected.threading == "none":
        raise ValueError(f"num-cores={threads} requires threading for runtime={mode}")
    requested = _requests(profile, options)
    _toolchain(profile, kind, options)
    attrs = {k: _plain(v) for k, v in options.items() if k not in ("profile", _DATA, "intrinsics")}
    state = Resolution(
        profile,
        kind,
        selected,
        threads,
        requested,
        attrs,
        (),
        {name: "no registered kernel implementation" for name in requested},
    )
    if requested and profile.version == 2:
        from ..intrin.match import inventory

        return inventory(state)
    return state
