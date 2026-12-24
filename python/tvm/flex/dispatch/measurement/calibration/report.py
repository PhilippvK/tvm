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

"""Audit calibration without loading a binary, executing a schedule or choosing a winner."""

import json
from pathlib import Path

from tvm.flex._schema import canonical_json

from .. import artifacts, host, protocol as p, workers, workspace as w
from . import deployment as dep, rules, worker


def _json(path):
    value = json.loads(path.read_text())
    w.match(path, value)
    return value


def _require(value, message):
    if not value:
        raise ValueError(message)


def _inventory(root):
    """Retain the debited prefix, even when a worker died before output verification."""
    calls = 0
    raw = []
    truncated = []
    for item in rules.ANCHORS:
        for phase in ("probe", "verify"):
            path = worker.trace(root, item, phase)
            if not path.exists():
                continue
            amount, rows, partial = rules.journal(path)
            calls += amount
            if partial:
                truncated.append(path.name)
            for i, event in enumerate(rows):
                if event["event"] == "raw":
                    current = rows[i - 1]["phase"]
                    verified = rows[i + 1 : i + 2] == [dict(event="verified", phase=current)]
                    raw.append(
                        dict(
                            item=item.key, phase=current, output_verified=verified, **event["block"]
                        )
                    )
    return dict(
        calls=calls,
        blocks=len(raw),
        truncated=truncated,
        raw=raw,
        builds=len(list((root / "steps").glob("*-build/begin.json"))),
    )


def _settings(root, end):
    domain = dep.read(root)
    _require(domain.run == dep.WINDOW, "expected a measured calibration")
    proof = dep.verify(root.parent / "preflight", domain.toolchain)
    _require(proof["identity"] == domain.host["preflight"], "different preflight")
    _require(w.inputs(root) == proof["inputs"], "different input commitment")
    _require(artifacts.digest(root / "bridge.so") == proof["bridge"], "different bridge")
    w.match(root / "bridge.json", dict(sha256=proof["bridge"]))
    _require(
        end["begin_ns"] == domain.host["begin_ns"]
        and 0 < end["stop_ns"] - end["begin_ns"] <= rules.WALL_SECONDS * 10 ** 9,
        "invalid wall interval",
    )
    host.Admission(**_json(root / "before-clock.json")).require()
    pid = _json(root / "worker.json")["pid"]
    _require(type(pid) is int and pid > 0, "invalid worker")
    w.match(root / "worker.json", dict(pid=pid, mask=[p.CPU]))
    w.match(root / "clock-debit.json", dict(reads=p.CLOCK_READS, pid=pid))
    return domain, proof, pid, workers.read_clock(root)


def _interval(root, item, phase, previous, deadline, pid):
    build = phase == "build"
    folder = worker.step(root, item, phase)
    binary = w.binary(root, item)
    w.match(
        folder / "request.json",
        dict(item=item.key, phase=phase, binary=None if build else binary.sha256),
    )
    start = _json(folder / "begin.json")["start_ns"]
    stop = _json(folder / "end.json")["stop_ns"]
    limit = p.BUILD_SECONDS if build else p.OBSERVATION_SECONDS
    _require(
        previous <= start < stop <= deadline and stop - start <= limit * 10 ** 9,
        "invalid step ordering or deadline",
    )
    if build:
        return stop, dict(build_ns=stop - start)
    w.match(folder / "started.json", dict(pid=pid))
    costs = _json(root / "costs" / f"{folder.name}.json")
    _require(
        costs["pid"] == pid
        and costs["sibling_ticks"] == 0
        and start <= costs["start_ns"] <= costs["stop_ns"] <= stop,
        "worker placement or interval changed",
    )
    for key in ("stage_ns", "load_ns", "reset_ns"):
        _require(type(costs[key]) is int and costs[key] >= 0, "invalid preparation cost")
    return stop, costs


def read(root):
    """Fail closed on changed evidence. Incomplete journals retain their raw diagnostics."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not (root / "end.json").exists():
        return dict(status="interrupted", **_inventory(root))
    end = _json(root / "end.json")
    _require(dep.files(root, "end.json") == end["files"], "window evidence changed")
    info = _inventory(root)
    info["wall_ns"] = end["stop_ns"] - end["begin_ns"]
    if end["stopped"] is not None:
        return dict(status="stopped", reason=end["stopped"], **info)
    _require(not info["truncated"], "truncated completed window")
    domain, proof, pid, clock = _settings(root, end)
    limits = rules.limits()
    _require(
        info["builds"] == limits["builds"]
        and info["calls"] <= limits["calls"]
        and info["blocks"] <= limits["blocks"],
        "exceeded calibration budget",
    )
    positions = set()
    expected = set()
    previous = end["begin_ns"]
    times = {}
    for item in rules.ANCHORS:
        key = item.key
        _require(
            canonical_json(dep.program_identity(root, item))
            == canonical_json(proof["programs"][key]),
            "different preflight program",
        )
        positions.add(worker.step(root, item, "build"))
        previous, times[key] = _interval(root, item, "build", previous, end["stop_ns"], pid)

    anchors = {}
    for item in rules.ANCHORS:
        key = item.key
        count = None
        probes = repeats = 0
        for phase in ("probe", "verify"):
            path = worker.trace(root, item, phase)
            folder = worker.step(root, item, phase)
            positions.add(folder)
            expected.add(path)
            previous, times[key][phase] = _interval(
                root, item, phase, previous, end["stop_ns"], pid
            )
            result, blocks = rules.replay(path, item, w.binary(root, item).sha256, clock, count)
            w.match(folder / "decision.json", result)
            if phase == "probe":
                probes = len(blocks)
                count = result.count
                if result.status == "exhausted":
                    break
            else:
                repeats = len(blocks) - p.WARMUP
        anchors[key] = dict(
            status=result.status,
            count=count or None,
            probe_blocks=probes,
            verification_blocks=repeats,
            minimum_ns=result.minimum_ns or None,
            minimum_ratio=result.minimum_ns / clock.threshold_ns if repeats else None,
        )

    _require(
        positions == set((root / "steps").iterdir()) and expected == set((root / "raw").iterdir()),
        "extra or missing calibration evidence",
    )
    passed = sum(row["status"] == "passed" for row in anchors.values())
    return dict(
        status="passed" if passed == len(anchors) else "incomplete",
        passed=passed,
        contract=domain.key,
        preflight=proof["identity"],
        compiler=domain.toolchain["compiler_revision"],
        clock=clock.to_dict(),
        threshold_ns=clock.threshold_ns,
        pid=pid,
        inputs=proof["inputs"],
        programs=proof["programs"],
        setup=_json(root / "setup.json"),
        anchors=anchors,
        overheads=times,
        limits=limits,
        **info,
    )
