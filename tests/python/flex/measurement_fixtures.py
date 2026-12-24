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

"""Inputs for the approved host-only measurement protocol."""

from dataclasses import replace
import json
import pytest

from tvm.flex.intrin import Catalog, Codegen, builtin_catalog
from tvm.flex.target import load_profile
from tvm.flex.dispatch.measurement import pilot, protocol as p

from planning_fixtures import three


def fixture(root):
    root.mkdir()
    (root / "graph.relay").write_text(three().astext(show_meta_data=True))
    catalog = builtin_catalog()
    multi = catalog.get("i8_multi4")
    unrolled = replace(multi, id="unrolled", priority=-1, options=Codegen(explicit_unroll=True))
    profile = {
        **load_profile("host_scalar").to_dict(),
        "version": 2,
        "catalog": Catalog((multi, unrolled, catalog.get("i8_dot4"))).to_dict(),
    }
    (root / "profile.json").write_text(json.dumps(profile, sort_keys=True))
    return root


def domain():
    return p.Contract("test", {"cpu": "test"}, {"toolchain": "untimed"}, pilot.QUEUE)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = fixture(tmp_path_factory.mktemp("study") / "inputs")
    return pilot.prepare(root, domain(), "c", "separate")
