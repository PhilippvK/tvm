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

"""Fresh-worker activation of the trusted example library from data only."""
from dataclasses import replace
import subprocess
import sys

import pytest

from leaf_fixtures import APPS, x60, updates
from tvm.flex.intrin import Catalog
from tvm.flex.intrin.library import validate


def profile():
    panels = [
        x60.Panel("ime1", 8, 16, 2),
        x60.Panel("rvv", 4, 32, 4),
        x60.ImportedPanel("rvv", 3, 6, 2, 1, "flex_x60_ext_other", "c" * 64),
    ]
    blocks = [
        replace(x60.kernel(p, 2), id=f"custom{i}", priority=100 + i) for i, p in enumerate(panels)
    ]
    return x60.profile("muse_pi_pro", blocks + list(updates.catalog().entries))


def test_install_json_in_clean_worker(tmp_path):
    board = profile()
    source = tmp_path / "board.json"
    source.write_text(board.to_json())
    code = """
import sys
import tvm
from tvm.flex.intrin.library import validate
from tvm.flex.target import load_profile
assert 'flex_models' not in sys.modules
profile=load_profile(sys.argv[1])
for k in profile.catalog.entries:
    try:
        validate(k)
    except ValueError as exc:
        assert 'missing' in str(exc)
    else:
        raise AssertionError("an unbound manifest enabled code")
sys.path.insert(0,sys.argv[2])
from flex_models import k1
import subprocess
def forbidden(*args,**kwargs):
    raise AssertionError("compiling an object at profile load time")
subprocess.run=forbidden
assert k1.install(sys.argv[1])==profile
assert k1.install(profile)==profile
for k in profile.catalog.entries:
    validate(k)
print(profile.digest)
"""
    assert (
        subprocess.check_output(
            [sys.executable, "-c", code, str(source), str(APPS)], text=True
        ).strip()
        == board.digest
    )


def test_reject_modified_assets_and_plain_board():
    sys.path.insert(0, str(APPS))
    try:
        from flex_models import k1
    finally:
        sys.path.pop(0)
    with pytest.raises(ValueError, match="catalog"):
        k1.install("muse_pi_pro")
    board = profile()
    assert k1.install(board) == board
    for entry in board.catalog.entries:
        validate(entry)
        forged = replace(entry, leaf=replace(entry.leaf, identity="1" * 64))
        with pytest.raises(ValueError, match="contract"):
            k1.install(replace(board, catalog=Catalog((forged,))))
        illegal = replace(entry, options=replace(entry.options, inline="always"))
        with pytest.raises(ValueError):
            k1.install(replace(board, catalog=Catalog((illegal,))))
