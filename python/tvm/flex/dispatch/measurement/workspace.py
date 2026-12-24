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

"""Immutable pilot inputs and an untimed check of every pre-selection program."""

from pathlib import Path

from tvm.flex._schema import canonical_json
from ..model import _digest
from ..validation import journal
from . import artifacts, host, native, pilot, protocol as p

CHECK = "untimed-check-v1"
CONDITIONS = tuple((b, m) for b in p.BACKENDS for m in p.PARTITIONS)


def save(path, data):
    journal.publish_new(path, (canonical_json(data) + "\n").encode())


def match(path, data):
    if path.read_text() != canonical_json(data) + "\n":
        raise ValueError(f"{path.name} differs from the frozen evidence")


def checks():
    return tuple(i for i in p.order() if i.boundary != "graph" or i.label in p.CONTROLS)


def partition(item):
    return item.label if item.label in p.PARTITIONS else "separate"


def initialize(root, contract, fixture):
    root.mkdir()
    for name in (
        "plans",
        "builds",
        "raw",
        "outcomes",
        "databases",
        "costs",
        "charges",
        "calibration",
    ):
        (root / name).mkdir()
    save(root / "contract.json", contract)
    save(root / "order.json", p.order())
    fixture(root / "inputs")


def read_contract(root):
    domain = p.Contract.from_json((root / "contract.json").read_text())
    if domain.queue != pilot.QUEUE:
        raise ValueError("unexpected study queue")
    match(root / "order.json", p.order())
    return domain


def prepare(root, domain, backend, mode, *, publish=False, packing=None):
    """Match both the source deployment and the context allocation in every process."""
    study = pilot.prepare(root / "inputs", domain, backend, mode, packing=packing)
    plan = root / "plans" / f"{backend}-{mode}.json"
    data = dict(binding=study.contract, plan=study.planner.plan, rows=study.rows)
    if publish:
        save(plan, data)
    elif plan.read_text() != canonical_json(data) + "\n":
        raise ValueError("plan or program changed across workers")
    return study


def path(root, item):
    return root / "builds" / artifacts.origin(item).key


def binary(root, item):
    return artifacts.Binary.from_json((path(root, item) / "binary.json").read_text())


def store(root, program):
    save(root / "builds" / program.item / "binary.json", program)


def inputs(root):
    return {
        name: artifacts.digest(root / "inputs" / name) for name in ("graph.relay", "profile.json")
    }


def _proof(root, domain):
    keys = tuple(i.key for i in checks())
    files = {}
    for item in checks():
        origin = artifacts.origin(item)
        if origin.key in files:
            continue
        folder = path(root, item)
        program = binary(root, item)
        if program.item != origin.key or artifacts.digest(folder / "model.so") != program.sha256:
            raise ValueError("changed preflight artifact")
        if program.graph and program.program != _digest(
            "measurement.graph", (program.graph, artifacts.digest(folder / "graph.json"))
        ):
            raise ValueError("changed preflight graph")
        files[origin.key] = artifacts.digest(folder / "binary.json")
    return {
        "check": domain.key,
        "verified": keys,
        "binaries": files,
        "inputs": inputs(root),
        "bridge": artifacts.digest(root / "bridge.so"),
        "plans": {
            f"{b}-{m}": artifacts.digest(root / "plans" / f"{b}-{m}.json") for b, m in CONDITIONS
        },
    }


def verify_check(root, tools):
    """A fresh deployment must pass the complete untimed preflight first."""
    domain = read_contract(root)
    if domain.run != CHECK or canonical_json(tools) != canonical_json(domain.toolchain):
        raise ValueError("incorrect preflight or changed toolchain")
    proof = _proof(root, domain)
    match(root / "check.json", proof)
    return proof


def check(root, fixture):
    """Build 90 unique binaries, checking 102 entries without any timing history."""
    root = Path(root).resolve()
    tools = host.toolchain()
    domain = p.Contract(CHECK, {"host": "untimed-cpu"}, tools, pilot.QUEUE)
    initialize(root, domain, fixture)
    native.compile_bridge(root / "bridge.so")
    save(root / "bridge.json", {"sha256": artifacts.digest(root / "bridge.so")})
    bridge = native.Bridge(root / "bridge.so")
    studies = {(b, m): prepare(root, domain, b, m, publish=True) for b, m in CONDITIONS}
    for item in checks():
        study = studies[item.backend, partition(item)]
        folder = path(root, item)
        if not folder.exists():
            store(root, artifacts.build(folder, study, artifacts.origin(item)))
        program = binary(root, item)
        call = artifacts.load(folder, program, study, item, bridge)
        call.check(max(p.COUNTS) if item.boundary == "tile" else 1)
    save(root / "check.json", _proof(root, domain))
    return verify_check(root, tools)
