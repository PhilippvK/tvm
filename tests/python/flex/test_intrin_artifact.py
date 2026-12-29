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

"""Source contracts, target-matched LLVM imports and artifact cache identity."""

from dataclasses import replace
import shutil
import subprocess

import pytest
import tvm
from tvm.flex.intrin import ABI, Codegen, builtin_catalog
from tvm.flex.intrin.artifact import artifact, canonicalize, source_code
from tvm.flex.target import resolve

HOST = "-device=flex_cpu -profile=host_scalar -intrinsics=portable_dotp,portable_multi_dotp"
M4 = "-device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp"


def test_c_source_and_hints():
    k = builtin_catalog().get("i8_multi4")
    options = Codegen(inline="never", unroll=2, vectorize=4, interleave=2)
    src = source_code(replace(k, options=options), "test_kernel")
    for marker in (
        "test_kernel",
        "noinline",
        "unroll_count(2)",
        "vectorize_width(4)",
        "interleave_count(2)",
    ):
        assert marker in src
    assert "restrict" not in src
    code = source_code(replace(k, options=Codegen(explicit_unroll=True)), "tile")
    assert "for (" not in code and "#pragma clang loop" not in code
    swapped = replace(k, abi=replace(k.abi, order=("acc", "b", "a")))
    assert "void tile(int32_t* acc, int8_t* b_ptr, int8_t* a_ptr)" in source_code(swapped, "tile")
    with pytest.raises(ValueError, match="symbol"):
        source_code(k, "evil);")


def test_c_cache_and_integrity():
    state = resolve("c " + HOST)
    a = artifact(state, "i8_dot4")
    b = artifact(state, "i8_dot4")
    assert a is b and a.payload == a.source
    assert a.pragma == "import_c" and a.symbol in a.payload
    assert a.key != artifact(state, "i8_multi4").key
    with pytest.raises(ValueError, match="integrity"):
        replace(a, payload=a.payload + " ")
    with pytest.raises(ValueError, match="symbol"):
        replace(a, symbol="other")
    with pytest.raises(ValueError, match="unknown"):
        artifact(state, "arm_dot2")
    with pytest.raises(ValueError, match="compiler"):
        artifact(resolve("llvm " + HOST), "i8_dot4", compiler="missing-flex-clang")


@pytest.mark.parametrize(
    "spec,name", [(HOST, "i8_dot4"), (HOST, "f32_dot4"), (HOST, "i8_multi4"), (M4, "arm_dot2")]
)
def test_llvm_contract(spec, name):
    if spec == M4 and "thumb" not in tvm.target.codegen.llvm_get_targets():
        pytest.skip("LLVM was built without thumb")
    state = resolve("llvm " + spec)
    a = artifact(state, name)
    assert a.pragma == "import_llvm" and a.payload != a.source
    assert "clang" in a.context.compiler and a.context.layout
    assert a.context.triple == state.options["mtriple"]
    assert f'target triple = "{a.context.triple}"' in a.payload
    assert f'target datalayout = "{a.context.layout}"' in a.payload
    assert f'source_filename = "{a.symbol}.c"' in a.payload
    assert f"@{a.symbol}(" in a.payload and "/tmp/" not in a.payload
    assert a is artifact(state, name)
    assert a.symbol != artifact(resolve("c " + spec), name).symbol
    if name == "arm_dot2":
        assert "llvm.arm.smlad" in a.payload
    # Parse the emitted dialect with the same LLVM major as the TVM backend.
    # Upstream binary distributions do not always install a versioned llvm-as.
    major = tvm.target.codegen.llvm_version_major()
    assembler = shutil.which(f"llvm-as-{major}")
    tool = (
        [assembler]
        if assembler
        else [f"clang-{major}", "-x", "ir", "-c", "-emit-llvm", "-target", a.context.triple, "-"]
    )
    subprocess.run([*tool, "-o", "/dev/null"], input=a.payload, text=True, check=True)
    for old, new, reason in (
        (a.symbol, "unexpected", "symbol"),
        (a.context.layout, "e-p:16:16", "layout"),
        (a.context.triple, "fake-vendor-arch", "triple"),
        (f"@{a.symbol}(ptr", f"@{a.symbol}(i32", "ABI"),
    ):
        with pytest.raises(ValueError, match=reason):
            canonicalize(
                a.payload.replace(old, new), a.symbol, a.context, state.profile.catalog.get(name)
            )


def test_cache_key_separates_target_and_options():
    base = resolve("llvm " + HOST)
    changed = resolve("llvm " + HOST + " -mattr=+sse4.1")
    a = artifact(base, "i8_dot4")
    assert a.key != artifact(changed, "i8_dot4").key
    assert a.key != artifact(resolve("llvm " + HOST + " -mcpu=penryn"), "i8_dot4").key
    kernel = base.profile.catalog.get("i8_dot4")
    source = source_code(replace(kernel, options=Codegen(inline="always")), "custom")
    assert "always_inline" in source


def test_native_import_rejects_mismatched_ir():
    """Exercise the importer independently of the Python canonicalizer."""
    from tvm import te

    target = tvm.target.Target("llvm " + HOST)
    a = artifact(resolve(target), "i8_dot4")
    x = te.placeholder((4,), name="x")
    y = te.compute((4,), lambda i: x[i] + 1, name="y")
    for ir, message in (
        (a.payload.replace(a.context.layout, "e-p:16:16"), "data layout"),
        (a.payload.replace(a.context.triple, "arm-linux-gnueabi"), "triple"),
        (a.payload + "\ndefine i32 @other() { ret i32 1 }\n", "single FLEX kernel"),
    ):
        schedule = te.create_schedule(y.op)
        schedule[y].pragma(y.op.axis[0], a.pragma, ir)
        with pytest.raises(tvm.error.TVMError, match=message):
            tvm.build(schedule, [x, y], target)
