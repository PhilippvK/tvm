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

"""Bind only the six anchor programs to a new, independently checked deployment."""

from functools import lru_cache
import json
import os
import time

from tvm.flex._schema import canonical_json

from ...model import _digest
from .. import artifacts, host, native, pilot, protocol as p, workspace as w
from . import rules


PREFLIGHT = "calibration-untimed-v1"
WINDOW = "calibration-host-serial-v1"


def contract(tools, admission=None, proof=None, begin=None):
    config = dict(protocol=rules.specification())
    if admission is None:
        return p.Contract(PREFLIGHT, config, tools, pilot.QUEUE)
    config.update(
        admission=admission.to_dict(),
        policy=host.policy(),
        preflight=proof["identity"],
        begin_ns=begin,
        timestamp_ns=time.time_ns(),
    )
    return p.Contract(WINDOW, config, tools, pilot.QUEUE)


def read(root):
    domain = p.Contract.from_json((root / "contract.json").read_text())
    w.match(root / "contract.json", domain)
    w.match(root / "order.json", rules.ANCHORS)
    if (
        domain.queue != pilot.QUEUE
        or domain.run not in (PREFLIGHT, WINDOW)
        or canonical_json(domain.host.get("protocol")) != canonical_json(rules.specification())
    ):
        raise ValueError("unexpected calibration contract")
    host.require_policy(domain.toolchain)
    if domain.run == PREFLIGHT:
        if domain != contract(domain.toolchain):
            raise ValueError("unexpected preflight configuration")
    else:
        host.Admission(**domain.host["admission"]).require()
    return domain


def files(root, exclude):
    """Fingerprint successful evidence without embedding absolute recovery paths."""
    return {
        str(path.relative_to(root)): artifacts.digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != root / exclude
    }


def program_identity(root, item):
    """Compare executable code independently of the deployment-specific manifest."""
    program = w.binary(root, item)
    folder = w.path(root, item)
    if program.item != item.key or artifacts.digest(folder / "model.so") != program.sha256:
        raise ValueError("changed anchor executable")
    graph = artifacts.digest(folder / "graph.json") if item.boundary == "graph" else None
    if program.graph and program.program != _digest("measurement.graph", (program.graph, graph)):
        raise ValueError("changed anchor graph")
    return dict(
        binary=program.sha256,
        graph=graph,
        imports=program.imports,
        text_bytes=program.text_bytes,
        file_bytes=program.file_bytes,
        workspace_bytes=program.workspace_bytes,
    )


def verify(root, tools, *, publish=False):
    """Authenticate the one untimed check per anchor and its pinned startup."""
    domain = read(root)
    if domain.run != PREFLIGHT or canonical_json(domain.toolchain) != canonical_json(tools):
        raise ValueError("different preflight deployment")
    evidence = files(root, "proof.json")
    if not publish:
        saved = json.loads((root / "proof.json").read_text())
        if saved["files"] != evidence:
            raise ValueError("changed preflight files")
    worker = json.loads((root / "worker.json").read_text())
    if worker["mask"] != [p.CPU] or not worker["pid"]:
        raise ValueError("preflight worker was not pinned")
    programs = {}
    for item in rules.ANCHORS:
        programs[item.key] = program_identity(root, item)
        w.match(
            root / "checks" / (item.key + ".json"),
            dict(pid=worker["pid"], calls=1, binary=programs[item.key]["binary"], verified=True),
        )
    data = dict(
        deployment=domain.key,
        files=evidence,
        programs=programs,
        inputs=w.inputs(root),
        bridge=evidence["bridge.so"],
    )
    proof = dict(identity=_digest("calibration.preflight", data), **data)
    if publish:
        w.save(root / "proof.json", proof)
    w.match(root / "proof.json", proof)
    return proof


def initialize(root, domain, fixture, proof=None):
    """Write all commitments before compiling or executing any anchor."""
    for name in ("plans", "builds", "steps", "raw", "costs", "checks"):
        (root / name).mkdir()
    w.save(root / "contract.json", domain)
    w.save(root / "order.json", rules.ANCHORS)
    fixture(root / "inputs")
    if proof and w.inputs(root) != proof["inputs"]:
        raise ValueError("different inputs from preflight")
    bridge = root / "bridge.so"
    begin = time.monotonic_ns()
    native.compile_bridge(bridge)
    elapsed = time.monotonic_ns() - begin
    if elapsed > p.BUILD_SECONDS * 10 ** 9:
        raise TimeoutError("bridge exceeded build limit")
    digest = artifacts.digest(bridge)
    if proof and digest != proof["bridge"]:
        raise ValueError("changed bridge")
    w.save(root / "bridge.json", dict(sha256=digest))
    plans = {}
    for backend in p.BACKENDS:
        packing = {}
        begin = time.monotonic_ns()
        w.prepare(root, domain, backend, "separate", publish=True, packing=packing)
        plans[backend] = dict(setup_ns=time.monotonic_ns() - begin, packing_ns=packing)
    w.save(root / "setup.json", dict(bridge_ns=elapsed, plans=plans))


@lru_cache(maxsize=2)
def local(root):
    domain = read(root)
    if canonical_json(host.toolchain()) != canonical_json(domain.toolchain):
        raise ValueError("deployment differs in worker")
    return domain


@lru_cache(maxsize=4)
def study(root, backend):
    return w.prepare(root, local(root), backend, "separate")


@lru_cache(maxsize=2)
def bridge(root):
    path = root / "bridge.so"
    w.match(root / "bridge.json", dict(sha256=artifacts.digest(path)))
    return native.Bridge(path, counts=rules.COUNTS)


def admitted(root):
    host.assert_worker()
    domain = local(root)
    if domain.run == WINDOW and host.policy() != domain.host["policy"]:
        raise ValueError("changed frequency policy")
    return domain


def start(root):
    admitted(root)
    for backend in p.BACKENDS:
        study(root, backend)
    bridge(root)
    admitted(root)
    return dict(pid=os.getpid(), mask=tuple(sorted(os.sched_getaffinity(0))))


def build(root, item):
    if item not in rules.ANCHORS or host.PAIR.intersection(os.sched_getaffinity(0)):
        raise ValueError("unexpected program or compiler placement")
    program = artifacts.build(w.path(root, item), study(root, item.backend), item)
    w.store(root, program)
    return program.sha256
