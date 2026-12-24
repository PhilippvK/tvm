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

"""Audit provenance, limits and stop decisions without invoking a program."""

import json

import pytest

from tvm.flex.dispatch.measurement.calibration import deployment as dep, engine, report, rules
from tvm.flex._schema import canonical_json
from test_calibration_engine import lab, fixture


def reseal(root):
    # Exercise semantic checks independently of the manifest.
    path = root / "end.json"
    data = json.loads(path.read_text())
    data["files"] = dep.files(root, "end.json")
    path.write_text(canonical_json(data) + "\n")


def test_exhaustion_and_short_are_local_to_one_anchor(lab):
    lab.times = [4000] * 39 + [4001] * 3 + [1999] * 5 + [2000] + [5000] * 200
    engine.launch(lab.base, fixture)
    value = report.read(lab.root)
    assert value["status"] == "incomplete" and value["passed"] == 4
    first, second, third = rules.ANCHORS[:3]
    assert value["anchors"][first.key]["status"] == "exhausted"
    short = value["anchors"][second.key]
    assert short["status"] == "short" and short["count"] == 1
    assert short["minimum_ratio"] == 1.0 and short["verification_blocks"] == 1
    assert value["anchors"][third.key]["status"] == "passed"
    assert value["calls"] == 24573 + 10 + 4 * 30
    assert value["blocks"] == 39 + 9 + 4 * 28
    assert value["builds"] == 6


def test_ceiling_is_exact_and_no_raw_results_are_omitted(lab):
    lab.times = ([4000] * 36 + [4001] * 3 + [2001] * 25) * 6
    engine.launch(lab.base, fixture)
    value = report.read(lab.root)
    assert value["status"] == "passed" and value["passed"] == 6
    assert value["calls"] == 761850 and value["blocks"] == 384
    assert sum(row["number"] for row in value["raw"]) == 761838
    assert all(
        v["count"] == 4096 and v["minimum_ratio"] == 2001 / 2000 for v in value["anchors"].values()
    )
    assert value["preflight"] == lab.preflight["identity"]
    assert value["preflight"] != value["contract"]


def test_partial_or_failed_windows_never_pass(lab):
    lab.tick = 1
    with pytest.raises(ValueError):
        engine.launch(lab.base, fixture)
    value = report.read(lab.root)
    assert value["status"] == "stopped" and value["calls"] == 1
    assert value["raw"][0]["sibling_ticks"] == 1
    (lab.root / "end.json").unlink()
    value = report.read(lab.root)
    assert value["status"] == "interrupted" and value["calls"] == 1
    with pytest.raises(FileExistsError):
        engine.launch(lab.base, fixture)


def test_integrity_is_independent_of_semantic_replay(lab):
    engine.launch(lab.base, fixture)
    root = lab.root
    before = report.read(root)
    assert report.read(root) == before and before["calls"] == 180
    for name in (
        "clock-debit.json",
        "worker.json",
        "order.json",
        "bridge.so",
        "inputs/profile.json",
        "builds/c-graph-trivial-00/model.so",
        "steps/c-tile-unrolled-00-probe/decision.json",
        "raw/c-tile-unrolled-00-verify.jsonl",
        "costs/c-tile-unrolled-00-probe.json",
    ):
        path = root / name
        original = path.read_bytes()
        path.write_text("{}\n")
        with pytest.raises(ValueError, match="evidence"):
            report.read(root)
        path.write_bytes(original)
    trace = root / "raw" / "c-tile-unrolled-00-verify.jsonl"
    original = trace.read_text()
    trace.write_text(original + original)
    reseal(root)
    with pytest.raises(ValueError):
        report.read(root)
    trace.write_text(original)
    (root / "raw" / "extra.jsonl").write_text(original)
    reseal(root)
    with pytest.raises(ValueError):
        report.read(root)


def test_resealed_wrong_placement_and_exceeded_deadline(lab):
    engine.launch(lab.base, fixture)
    path = lab.root / "costs" / "llvm-graph-trivial-00-probe.json"
    original = path.read_text()
    path.write_text(canonical_json(dict(json.loads(original), sibling_ticks=1)) + "\n")
    reseal(lab.root)
    with pytest.raises(ValueError):
        report.read(lab.root)
    path.write_text(original)
    reseal(lab.root)
    path = lab.root / "end.json"
    data = json.loads(path.read_text())
    data["stop_ns"] = data["begin_ns"] + 900 * 10 ** 9 + 1
    path.write_text(canonical_json(data) + "\n")
    with pytest.raises(ValueError):
        report.read(lab.root)


def test_interrupted_write_counts_only_complete_debits(tmp_path):
    root = tmp_path / "measured"
    raw = root / "raw"
    raw.mkdir(parents=True)
    trace = raw / (rules.ANCHORS[0].key + "-probe.jsonl")
    trace.write_text('{"event":"debit","number":4,"phase":"probe"}\n{"event":"raw"')
    value = report.read(root)
    assert value["status"] == "interrupted" and value["truncated"] == [trace.name]
    assert value["calls"] == 4 and value["blocks"] == 0


def test_bad_proof_identity_cannot_create_a_window(lab):
    with pytest.raises(ValueError, match="preflight identity"):
        engine.launch(lab.base, fixture, identity="0" * 64)
    assert not lab.root.exists()
