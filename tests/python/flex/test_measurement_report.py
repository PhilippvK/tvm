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

"""Descriptive comparisons, unknown runtime and interrupted evidence."""

import pytest
from tvm.flex.dispatch.measurement import report, protocol as p, workspace as w
from measurement_fixtures import fixture, domain


def test_describe_includes_all_twenty():
    values = tuple(n / 1e6 for n in range(1, 21))
    summary = report.describe(values)
    assert summary["mean_us"] == pytest.approx(10.5)
    assert summary["median_us"] == pytest.approx(10.5)
    assert summary["min_us"] == 1 and summary["max_us"] == 20
    assert summary["sd_us"] > 0
    assert tuple(summary["run_secs"]) == values
    with pytest.raises(ValueError):
        report.describe(values[:-1])


def test_pair_requires_both_observations_and_controls_are_separate():
    first = p.Item("c", "scheduled", "separate", 1)
    second = p.Item("c", "scheduled", "union", 1)
    costs = {first.key: 3.0, second.key: 4.5}
    assert report.pairs(costs)["c"][0]["union_minus_separate_us"] == 1.5
    assert report.pairs(costs)["c"][1]["union_minus_separate_us"] is None
    assert report.pairs(costs)["llvm"][0]["union_minus_separate_us"] is None
    assert report.controls(costs, "c")["default"]["serial_us"] is None
    costs.update({p.Item("c", "scheduled", "trivial", i).key: 1.0 for i in range(3)})
    costs[p.Item("c", "graph", "trivial").key] = 5.0
    refs = report.controls(costs, "c")
    assert refs["trivial"]["serial_us"] == 3 and refs["trivial"]["graph_minus_serial_us"] == 2
    assert refs["default"]["graph_us"] is None


def test_interrupted_window_exposes_charged_prefix_without_replay(tmp_path):
    root = tmp_path / "test"
    w.initialize(root, domain(), fixture)
    first = p.order()[0]
    w.save(root / "charges" / f"{first.key}.json", {"ordinal": 1, "item": first, "start_ns": 10})
    w.save(root / "raw" / f"{first.key}.jsonl", {"event": "debit", "phase": "block", "number": 8})
    info = report.inventory(root)
    assert info["unfinished"] == [first.key] and info["unused"] == 105
    assert info["debited_calls"] == 8 and not info["terminal"]
    assert not list((root / "outcomes").iterdir())
    w.save(
        root / "charges" / f"{p.order()[3].key}.json",
        {"ordinal": 4, "item": p.order()[3], "start_ns": 11},
    )
    with pytest.raises(ValueError, match="prefix"):
        report.inventory(root)


def test_unknown_or_excess_raw_activities_are_rejected(tmp_path):
    root = tmp_path / "test"
    w.initialize(root, domain(), fixture)
    first = p.order()[0]
    w.save(root / "charges" / f"{first.key}.json", {"ordinal": 1, "item": first, "start_ns": 10})
    w.save(root / "raw" / f"foreign.jsonl", {"event": "debit", "phase": "block", "number": 8})
    with pytest.raises(ValueError, match="unpaid"):
        report.inventory(root)
    (root / "raw" / "foreign.jsonl").unlink()
    row = '{"event":"debit","number":8,"phase":"block"}\n'
    (root / "raw" / f"{first.key}.jsonl").write_text(row * 26)
    with pytest.raises(ValueError, match="budget"):
        report.inventory(root)


def test_failed_window_has_no_comparison_and_never_accepts_an_extra_attempt(tmp_path):
    from dataclasses import replace

    root = tmp_path / "interrupted"
    fake = replace(domain(), run="host-serial-1", host={"preflight": "test"})
    w.initialize(root, fake, fixture)
    assert report.read(root)["comparisons"] is None
    w.save(root / "end.json", dict(charged=1, terminal=0, unused=106, stopped="interrupted"))
    with pytest.raises(ValueError, match="wall"):
        report.inventory(root)
