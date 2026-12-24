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

"""Exercise the actual measured ABI with clocks disabled."""

from dataclasses import replace

import pytest

from tvm.flex.dispatch.measurement import artifacts as a, native, pilot, protocol as p
from measurement_fixtures import fixture, domain, prepared


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    path = tmp_path_factory.mktemp("bridge") / "bridge.so"
    native.compile_bridge(path)
    return native.Bridge(path)


@pytest.mark.parametrize("kind", p.BACKENDS)
def test_compile_all_boundaries(tmp_path, bridge, kind):
    study = pilot.prepare(fixture(tmp_path / "inputs"), domain(), kind, "separate")
    for item in (
        p.Item(kind, "tile", "i8_dot4"),
        p.Item(kind, "tile", "unrolled"),
        p.Item(kind, "scheduled", "separate", 4),
        p.Item(kind, "scheduled", "separate", 19),
        p.Item(kind, "scheduled", "separate", 6),
        p.Item(kind, "graph", "default"),
        p.Item(kind, "graph", "trivial"),
    ):
        path = tmp_path / item.key
        binary = a.build(path, study, item)
        assert binary == a.Binary.from_json(binary.to_json())
        assert binary.file_bytes > binary.text_bytes > 0
        assert binary.contract == study.contract.key
        call = a.load(path, binary, study, item, bridge)
        call.check(4 if item.boundary == "tile" else 1)
        if item.boundary == "graph":
            for i in range(3):
                sub = p.Item(kind, "scheduled", item.label, i)
                a.load(path, binary, study, sub, bridge).check()
        with pytest.raises(ValueError, match="digest"):
            a.load(path, replace(binary, sha256="0" * 64), study, item, bridge)


def test_wrong_program_is_rejected(tmp_path, bridge, prepared):
    item = p.Item("c", "scheduled", "separate", 19)
    path = tmp_path / item.key
    binary = a.build(path, prepared, item)
    assert binary.imports[0].id == "unrolled"
    for wrong in (
        replace(item, index=20),
        replace(item, label="union"),
        replace(item, backend="llvm"),
    ):
        with pytest.raises(ValueError, match="different"):
            a.load(path, binary, prepared, wrong, bridge)
    with pytest.raises(ValueError, match="different"):
        a.load(path, replace(binary, contract="other"), prepared, item, bridge)
    with pytest.raises(ValueError, match="evidence|import"):
        a.load(path, replace(binary, imports=()), prepared, item, bridge)
    with pytest.raises(ValueError, match="report"):
        a.build(tmp_path / "winner", prepared, p.Item("c", "graph", "separate"))
