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

"""Typed metadata has no dependency on a code generator or registered instruction."""

from dataclasses import FrozenInstanceError, replace
import json
import pytest

from tvm.flex.intrin import (
    ABI,
    Codegen,
    Implementation,
    Instruction,
    Kernel,
    Layout,
    Operation,
    Requirements,
)


def sample():
    op = Operation("dot", 1, 1, 4, "int8", "int8", "int32", "update")
    return Kernel(
        "i8dot",
        "portable_dotp",
        Instruction(op),
        ABI("int8", "int8", "int32"),
        Implementation("fixed", "dot_i8_v1"),
    )


def test_record_identity():
    k = sample()
    assert k == Kernel.from_json(k.to_json())
    assert k.instruction == Instruction.from_json(k.instruction.to_json())
    assert (
        len(
            {
                k.digest,
                k.instruction.digest,
                k.instruction.op.digest,
                k.abi.digest,
                k.implementation.digest,
            }
        )
        == 5
    )
    with pytest.raises(FrozenInstanceError):
        k.id = "mutated"
    changed = replace(k, options=Codegen(inline="never"))
    assert changed.digest != k.digest and changed.instruction == k.instruction
    source = k.to_dict()
    source["abi"]["order"].reverse()
    assert k.abi.order == ("a", "b", "acc")
    assert Kernel.from_json(json.dumps(source)).abi.order == ("acc", "b", "a")


@pytest.mark.parametrize(
    "kind,m,n", [("dot", 1, 1), ("multi_dot", 1, 4), ("gemv", 4, 1), ("gemm", 4, 8)]
)
def test_operations(kind, m, n):
    op = Operation(kind, m, n, 4, "int8", "int8", "int32", "initialize")
    direct = Instruction(op)
    transposed = replace(direct, layout=Layout(rhs_order="kn", interleave=2))
    assert direct.op == transposed.op and direct.digest != transposed.digest
    assert transposed.layout.rhs_order == "kn"
    assert Instruction.from_json(transposed.to_json()) == transposed


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"version": 99}, "version"),
        ({"bad": True}, "unknown"),
        ({"id": "xx / invalid"}, "id"),
        ({"family": "!bad"}, "family"),
        ({"priority": True}, "int"),
    ],
)
def test_manifest_errors(change, reason):
    data = {**sample().to_dict(), **change}
    with pytest.raises(ValueError, match=reason):
        Kernel.from_json(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        Kernel.from_json('{"id":"first","id":"second"}')


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"m": 0}, "positive"),
        ({"n": 2}, "dot"),
        ({"k": -1}, "positive"),
        ({"kind": "weird"}, "kind"),
        ({"lhs": "float32"}, "dtype"),
        ({"accumulator": "int8"}, "dtype"),
        ({"reduction": "implicit"}, "reduction"),
    ],
)
def test_operation_errors(change, reason):
    with pytest.raises(ValueError, match=reason):
        replace(sample().instruction.op, **change)


def test_required_reduction_semantics():
    data = sample().to_dict()
    del data["instruction"]["op"]["reduction"]
    with pytest.raises(ValueError, match="reduction"):
        Kernel.from_json(json.dumps(data))


def test_abi_and_layout():
    k = sample()
    with pytest.raises(ValueError, match="ABI"):
        replace(k, abi=replace(k.abi, lhs="uint8"))
    with pytest.raises(ValueError, match="alias"):
        replace(k.abi, noalias=True)
    with pytest.raises(ValueError, match="argument"):
        replace(k.abi, order=("a", "a", "acc"))
    with pytest.raises(ValueError, match="return"):
        replace(k.abi, passing="pointer")
    with pytest.raises(ValueError, match="scalar"):
        replace(k, instruction=Instruction(replace(k.instruction.op, kind="multi_dot", n=4)))
    with pytest.raises(ValueError, match="stride"):
        Layout(strides="unknown")
    with pytest.raises(ValueError, match="interleave"):
        replace(k.instruction, layout=Layout(interleave=3))
    with pytest.raises(ValueError, match="alignment"):
        Requirements(alignment=3)
    with pytest.raises(ValueError, match="lane"):
        replace(k.instruction, lane_dtype="uint8")


def test_generator_contract():
    with pytest.raises(ValueError, match="provider"):
        Implementation("pair", "../../custom")
    with pytest.raises(ValueError, match="inline"):
        Codegen(inline="sometimes")
    with pytest.raises(ValueError, match="unroll"):
        Codegen(explicit_unroll=True, unroll=2)
    with pytest.raises(ValueError, match="runtime"):
        Requirements(runtimes=("cuda",))
    with pytest.raises(ValueError, match="workspace"):
        Requirements(workspace=-1)
