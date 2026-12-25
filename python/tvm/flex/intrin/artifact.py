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

"""Materialize target-specific C or LLVM import text from an approved catalog entry."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re
import shutil
import subprocess
from typing import Tuple

from .match import target_checks
from .schema import Record
from .source import source_code


def _hash(*parts):
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


@dataclass(frozen=True)
class Context(Record):
    backend: str
    triple: str
    normalized: str
    layout: str
    cpu: str
    attributes: Tuple[str, ...]
    abi: str
    arch: str
    compiler: str


@dataclass(frozen=True)
class Artifact(Record):
    """The key identifies inputs, integrity also covers the generated payload."""

    key: str
    symbol: str
    kernel_digest: str
    context: Context
    source: str
    payload: str
    integrity: str

    @property
    def pragma(self):
        return "import_" + self.context.backend

    def _check(self):
        if self.symbol != "flex_uk_" + self.key[:32]:
            raise ValueError("inconsistent kernel symbol")
        if self.integrity != _hash(
            self.key, self.kernel_digest, self.context.digest, self.source, self.payload
        ):
            raise ValueError("kernel artifact integrity check failed")


def _run(args, source=None):
    try:
        p = subprocess.run(
            args, input=source, text=True, capture_output=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        raise ValueError(f"kernel compiler failed: {err}") from err
    if p.returncode:
        raise ValueError(f"kernel compiler exited with {p.returncode}: {p.stderr[-900:]}")
    return p.stdout


@lru_cache(maxsize=8)
def _version(executable, major):
    version = _run([executable, "--version"]).splitlines()[0]
    if not re.search(rf"clang version {major}\.", version):
        raise ValueError(f"compiler must match LLVM {major}, got {version}")
    return version


def _context(state, compiler):
    options = state.options
    triple = str(options.get("mtriple", ""))
    normalized = triple
    layout = version = executable = ""
    if state.kind == "llvm":
        from tvm import get_global_func
        from tvm.target import Target, codegen

        major = codegen.llvm_version_major()
        executable = shutil.which(compiler or f"clang-{major}")
        if executable is None:
            raise ValueError(
                f"missing compiler {compiler or f'clang-{major}'} for FLEX LLVM import"
            )
        version = _version(executable, major)
        opts = {k: options[k] for k in ("mtriple", "mcpu", "mattr", "mabi") if k in options}
        target = Target({"kind": "llvm", **opts})
        get_layout = get_global_func("target.llvm_get_target_layout")
        triple, normalized, layout = map(str, get_layout(target))
    return (
        Context(
            state.kind,
            triple,
            normalized,
            layout,
            str(options.get("mcpu", "")),
            options.get("mattr", ()),
            str(options.get("mabi", "")),
            str(options.get("march", "")),
            version,
        ),
        executable,
    )


def _abi_types(entry):
    abi = entry.abi
    acc = "float" if abi.accumulator == "float32" else "i32"
    types = {
        "a": "ptr",
        "b": "ptr",
        "acc": acc if abi.passing == "value" else "ptr",
        "lda": "i64",
        "ldc": "i64",
    }
    return ("void" if abi.returns == "void" else acc), [types[k] for k in abi.order]


def _parameter_types(source):
    """Read primitive ABI types from Clang's single-line argument list.

    Only top-level commas separate parameters. Newer Clang releases emit
    attributes such as captures(none) and initializes((0, 4), (8, 12)).
    """
    depth = start = 0
    types = []
    for pos, char in enumerate(source):
        if char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
        elif not depth and char in ",)":
            fields = source[start:pos].split()
            if not fields:
                if not types and char == ")":
                    return []
                raise ValueError("empty LLVM function parameter")
            types.append(fields[0])
            if char == ")":
                return types
            start = pos + 1
    raise ValueError("unterminated LLVM function parameter list")


def canonicalize(text, symbol, context, entry):
    """Validate a single Clang-generated definition and normalize only provenance and spelling."""
    layouts = re.findall(r'^target datalayout = "([^"]+)"$', text, re.M)
    if layouts != [context.layout]:
        raise ValueError("LLVM data layout conflicts with target machine")
    triples = re.findall(r'^target triple = "([^"]+)"$', text, re.M)
    if len(triples) != 1 or triples[0] not in (context.triple, context.normalized):
        raise ValueError("LLVM triple conflicts with target machine")
    definitions = re.findall(r"^define (.+?) @([a-zA-Z0-9_]+)\((.*)$", text, re.M)
    if len(definitions) != 1 or definitions[0][1] != symbol:
        raise ValueError(f"expected a single definition of symbol {symbol}")
    result, _, params = definitions[0]
    types = _parameter_types(params)
    if (result.split()[-1], types) != _abi_types(entry):
        raise ValueError("LLVM function ABI disagrees with the catalog")
    if entry.implementation.provider == "ime1_gemm_i8_v1":
        from .ime1 import SYMBOL

        if f"call void @{SYMBOL}(" not in text:
            raise ValueError("Clang did not emit the required IME1 update")
    if entry.implementation.provider == "rvv_multi_i8_v1" and "@llvm.riscv.vwmacc." not in text:
        raise ValueError("Clang did not emit the required vwmacc intrinsic")
    if entry.implementation.provider == "arm_smlad_v1" and "@llvm.arm.smlad(" not in text:
        raise ValueError("Clang did not emit the required SMLAD intrinsic")
    text = re.sub(r"^; ModuleID = .*$", f"; ModuleID = '{symbol}.c'", text, count=1, flags=re.M)
    text = re.sub(
        r"^source_filename = .*$", f'source_filename = "{symbol}.c"', text, count=1, flags=re.M
    )
    text = text.replace(f'target triple = "{triples[0]}"', f'target triple = "{context.triple}"')
    tag = f'"tvm.flex.inline"="{entry.options.inline}"'
    if '"tvm.flex.inline"' in text:
        if tag not in text:
            raise ValueError("LLVM inline policy mismatch")
        return text
    text, count = re.subn(
        r"^(define [^\n]+) \{$", lambda m: m[1] + " " + tag + " {", text, flags=re.M
    )
    if count != 1:
        raise ValueError("unexpected LLVM definition")
    return text


def _llvm(source, symbol, context, entry, compiler):
    flags = [
        compiler,
        f"--target={context.triple}",
        "-ffreestanding",
        "-O3",
        "-g0",
        "-fno-ident",
        "-ffp-contract=off",
        "-Werror",
        "-S",
        "-emit-llvm",
        "-x",
        "c",
    ]
    if context.cpu:
        option = "-march" if context.triple.startswith(("x86", "i386", "i686")) else "-mcpu"
        flags.append(f"{option}={context.cpu}")
    if context.abi:
        flags.append("-mabi=" + context.abi)
    for feature in context.attributes:
        flags.extend(("-Xclang", "-target-feature", "-Xclang", feature))
    text = _run([*flags, "-", "-o", "-"], source)
    return canonicalize(text, symbol, context, entry)


@lru_cache(maxsize=256)
def _identity(entry, context):
    template = source_code(entry, "flex_placeholder", external=context.backend == "llvm")
    key = _hash("flex.import.v1", entry.digest, context.digest, template)
    symbol = "flex_uk_" + key[:32]
    return key, symbol, template


@lru_cache(maxsize=128)
def _materialize(entry, context, executable):
    external = context.backend == "llvm"
    key, symbol, template = _identity(entry, context)
    source = template.replace("flex_placeholder", symbol)
    payload = _llvm(source, symbol, context, entry, executable) if external else source
    return Artifact(
        key,
        symbol,
        entry.digest,
        context,
        source,
        payload,
        _hash(key, entry.digest, context.digest, source, payload),
    )


def artifact(resolution, entry_id, *, compiler=None):
    """Run only an explicitly chosen compiler or the Clang matching this TVM installation."""
    if resolution.profile.version != 2:
        raise ValueError("target has no frozen catalog")
    entry = resolution.profile.catalog.get(entry_id)
    problems = list(target_checks(entry, resolution))
    if problems:
        raise ValueError(f"{entry_id}: {problems[0].code} ({problems[0].detail})")
    context, executable = _context(resolution, compiler)
    return _materialize(entry, context, executable)


def lookup_symbols(resolution, symbols):
    """Resolve emitted symbols without registering intrinsics or compiling unused entries."""
    pending = set(symbols)
    if not pending:
        return {}
    if resolution.profile.version != 2:
        raise ValueError("kernel symbols require a version 2 profile")
    context, executable = _context(resolution, None)
    matched = {}
    for entry in resolution.profile.catalog.entries:
        if entry.family not in resolution.enabled or any(target_checks(entry, resolution)):
            continue
        _, symbol, _ = _identity(entry, context)
        if symbol in pending:
            matched[symbol] = entry, _materialize(entry, context, executable)
            pending.remove(symbol)
            if not pending:
                break
    if pending:
        raise ValueError(f"unrecognized or disabled FLEX symbols {sorted(pending)}")
    return matched
