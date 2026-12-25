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

"""Clang parameter attributes can contain parentheses and nested ranges."""

from types import SimpleNamespace
import pytest
from tvm.flex.intrin.artifact import canonicalize


def check(signature):
    entry = SimpleNamespace(
        abi=SimpleNamespace(
            order=("a", "b", "acc"), accumulator="int32", passing="pointer", returns="void"
        ),
        implementation=SimpleNamespace(provider="generic"),
        options=SimpleNamespace(inline="never"),
    )
    ctx = SimpleNamespace(layout="e", triple="riscv64-linux-gnu", normalized="riscv64-linux-gnu")
    ir = (
        'target datalayout = "e"\ntarget triple = "riscv64-linux-gnu"\ndefine void @probe('
        + signature
        + " #0 {\n  ret void\n}\n"
    )
    return canonicalize(ir, "probe", ctx, entry)


def test_nested_parameter_attributes():
    signature = "ptr readonly captures(none) %a, ptr %b, ptr initializes((0, 4), (8, 12)) %c)"
    assert signature in check(signature)


@pytest.mark.parametrize(
    "signature",
    [
        "ptr captures(none) %a, ptr %b, i32 %c)",
        "ptr captures(none) %a, ptr %b, ptr %c, ptr %extra)",
        "ptr %a, ptr %b, ptr initializes((0,4)) %c",
        "ptr %a, ptr %b, ptr %c,)",
    ],
)
def test_bad_definition(signature):
    with pytest.raises(ValueError):
        check(signature)
