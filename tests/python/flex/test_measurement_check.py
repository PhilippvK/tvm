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

"""Check the untimed workspace and the binding to the subsequent measured queue."""

from dataclasses import replace
import json
import pytest

from tvm.flex.dispatch.measurement import workspace as w, protocol as p
from measurement_fixtures import fixture, domain, prepared


def test_preflight_has_no_selected_models():
    checks = w.checks()
    assert len(checks) == 102 and sum(item.candidate for item in checks) == 80
    assert len({w.artifacts.origin(i) for i in checks}) == 90
    assert [i for i in p.order() if i not in checks] == [
        i for i in p.order() if i.boundary == "graph" and i.label in p.PARTITIONS
    ]
    assert w.partition(p.Item("llvm", "graph", "union")) == "union"
    assert w.partition(p.Item("llvm", "graph", "trivial")) == "separate"


def test_workspace_requires_new_identity_and_precise_order(tmp_path):
    root = tmp_path / "proof"
    w.initialize(root, domain(), fixture)
    with pytest.raises(FileExistsError):
        w.initialize(root, domain(), fixture)
    contract = w.read_contract(root)
    assert contract == domain()
    assert not list(root.rglob("*clock*"))
    path = root / "order.json"
    path.write_text(json.dumps(list(reversed(json.loads(path.read_text())))))
    with pytest.raises(ValueError, match="order"):
        w.read_contract(root)


def test_proof_cannot_be_substituted(tmp_path):
    root = tmp_path / "check"
    check = replace(domain(), run=w.CHECK)
    w.initialize(root, check, fixture)
    with pytest.raises((FileNotFoundError, ValueError)):
        w.verify_check(root, check.toolchain)
    with pytest.raises(ValueError, match="toolchain"):
        w.verify_check(root, {"compiler": "changed"})


def test_worker_reproduces_its_own_plan(tmp_path, prepared):
    root = tmp_path / "proof"
    w.initialize(root, domain(), fixture)
    study = w.prepare(root, domain(), "c", "separate", publish=True)
    again = w.prepare(root, domain(), "c", "separate")
    assert again.planner.plan == study.planner.plan
    assert again.rows == prepared.rows
    (root / "plans" / "c-separate.json").write_text("{}")
    with pytest.raises(ValueError, match="plan"):
        w.prepare(root, domain(), "c", "separate")
