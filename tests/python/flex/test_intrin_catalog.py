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

"""Check data-only lookup, identity and self-contained profile replay."""

from dataclasses import replace
import json
import subprocess
import sys

import pytest
import tvm
from tvm.flex.intrin import Catalog, Codegen, Implementation, builtin_catalog, load_catalog


def test_order_and_index(tmp_path):
    entries = builtin_catalog()
    assert len(entries.entries) >= 4
    (dot,) = entries.find(family="portable_dotp", kind="dot", dtypes=("int8", "int8", "int32"))
    assert dot.id == "i8_dot4" and dot.implementation.mode == "fixed"
    assert entries.get(dot.id) is dot
    assert entries.merge(entries) == entries
    assert entries.digest == Catalog(tuple(reversed(entries.entries))).digest
    assert not entries.find(family="ime1")
    assert entries.find(kind="multi_dot")[0].implementation.mode == "pair"
    assert entries.find(dtypes=("float32",) * 3)[0].implementation.mode == "kernel"
    path = tmp_path / "kernels.json"
    path.write_text(entries.to_json())
    assert load_catalog(path) == entries
    with pytest.raises(ValueError, match="conflict"):
        entries.merge(Catalog((replace(dot, priority=10),)))
    with pytest.raises(ValueError, match="unknown"):
        entries.get("absent")


def test_provider_is_not_executable_metadata(tmp_path):
    dot = builtin_catalog().get("i8_dot4")
    with pytest.raises(ValueError, match="provider"):
        Catalog((replace(dot, implementation=Implementation("fixed", "arbitrary_plugin")),))
    with pytest.raises(ValueError, match="provider"):
        Catalog((replace(dot, implementation=Implementation("kernel", "dot_i8_v1")),))
    with pytest.raises(ValueError, match="provider"):
        Catalog((replace(dot, implementation=Implementation("fixed", "dot_i8_v1", 2)),))
    path = tmp_path / "corrupt.json"
    path.write_text('{"entries":[],"version":1,"version":2}')
    with pytest.raises(ValueError, match="duplicate"):
        load_catalog(path)
    path.write_text('{"entries":[]}')
    with pytest.raises(ValueError, match="version"):
        load_catalog(path)


def test_lookup_does_not_materialize():
    code = """
import sys
from tvm.flex.intrin import builtin_catalog, Catalog
a=builtin_catalog()
b=Catalog.from_json(a.to_json())
assert b.find(family="portable_dotp")
assert "tvm.flex.intrin.artifact" not in sys.modules
assert "tvm.flex.intrin.tensorize" not in sys.modules
assert "tvm.flex.workload" not in sys.modules
assert "tvm.tir.tensor_intrin" not in sys.modules
print(b.digest)
"""
    assert (
        subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        == builtin_catalog().digest
    )
