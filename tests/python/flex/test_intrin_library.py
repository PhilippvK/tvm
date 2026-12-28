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

"""Test the data-only leaf and trusted body boundary."""

import pytest


def test_provider_neutral_initializing_tiles():
    from tvm.flex.intrin import ABI, Instruction, Kernel, Layout, Operation, Implementation
    from tvm.flex.intrin import Requirements
    from tvm.flex.intrin.library import bind, validate
    from tvm.flex.intrin.schema import Leaf
    from dataclasses import replace

    # A leaf generator may implement a family of K values. It cannot change
    # the admitted byte order, lane width, ABI, or required extensions.
    k = Kernel(
        "tile",
        "portable_dotp",
        Instruction(
            Operation("gemv", 16, 1, 576, "int8", "int8", "int32", "initialize"),
            Layout(lhs_order="km"),
        ),
        ABI("int8", "int8", "int32", "pointer", "void"),
        Implementation("pair", "local_example"),
        Requirements(kinds=("c",), runtimes=("crt",)),
        leaf=Leaf(extent="logical", alignment=16),
    )
    generated = []
    entry = bind(k, lambda tile: generated.append(tile.id), source=b"reference")
    validate(entry)
    validate(replace(entry, id="different"))
    assert not generated
    with pytest.raises(ValueError):
        validate(replace(entry, instruction=replace(entry.instruction, layout=Layout())))
    with pytest.raises(ValueError):
        validate(
            replace(entry, requirements=replace(entry.requirements, extensions=("x_required",)))
        )
    with pytest.raises(ValueError):
        validate(replace(entry, leaf=replace(entry.leaf, alignment=32)))
    with pytest.raises(ValueError):
        validate(replace(entry, leaf=replace(entry.leaf, extent="fixed")))
    assert type(entry).from_json(entry.to_json()) == entry
    with pytest.raises(ValueError):
        bind(
            replace(k, instruction=replace(k.instruction, layout=Layout())),
            lambda tile: (),
            source=b"other",
        )
