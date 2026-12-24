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

"""Calibration decisions and replay using exact synthetic clock increments only."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from tvm.flex.dispatch.measurement import protocol as p
from tvm.flex.dispatch.measurement.calibration import rules

CLOCK = p.Clock(1, 2, 1000)
ITEM = p.anchor("c", "tile")
DIGEST = "4" * 64


class Script:
    """Supply one elapsed duration per call, without using a host clock."""

    def __init__(self, values, **changes):
        self.values = iter(values)
        self.changes = changes
        self.numbers = []
        self.checked = []
        self.batch = SimpleNamespace(verify=self.checked.append)
        self.checks = 0

    def check(self):
        self.checks += 1

    def measure(self, number):
        self.numbers.append(number)
        return replace(
            p.Block(number, next(self.values), 1, 1, True, True, 0, 0, 0), **self.changes
        )


def run(root, call, count=None):
    path = root / "events"
    value = rules.run(path, ITEM, DIGEST, CLOCK, call, count)
    replayed, blocks = rules.replay(path, ITEM, DIGEST, CLOCK, count)
    assert value == replayed
    assert [b.number for b in blocks] == call.numbers == call.checked
    assert rules.journal(path)[0] == sum(call.numbers) + call.checks
    return value


def test_protocol_limits_and_order():
    assert [i.key for i in rules.ANCHORS] == [
        "c-tile-unrolled-00",
        "llvm-tile-unrolled-00",
        "llvm-scheduled-separate-19",
        "c-scheduled-separate-19",
        "llvm-graph-trivial-00",
        "c-graph-trivial-00",
    ]
    assert len(set(rules.ANCHORS)) == 6
    assert rules.COUNTS == tuple(2 ** i for i in range(13))
    assert rules.limits() == dict(calls=761850, blocks=384, builds=6, bridges=1, wall_seconds=900)
    assert p.call_limit() == 681678 and max(p.COUNTS) == 256
    with pytest.raises(ValueError, match="length"):
        p.Block(512, 10, 1, 1, True, True, 0, 0, 0).validate(512)


def test_triplets_first_hit_and_strict_margin(tmp_path):
    call = Script([4100, 4000, 4200, 100, 100, 9000, 4001, 4002, 4003])
    value = run(tmp_path, call)
    assert call.numbers == [1] * 3 + [2] * 3 + [4] * 3
    assert value.status == "frozen" and value.count == 4
    assert call.checks == 0


def test_exhausted_without_single_probe_promotion(tmp_path):
    call = Script([4100, 4100, 4000] * 13)
    value = run(tmp_path, call)
    assert value.status == "exhausted" and value.count == 0
    assert len(call.numbers) == 39 and sum(call.numbers) == 24573


def test_maximum_complete_sequence(tmp_path):
    call = Script([1] * 5 + [2001] * 19 + [2999])
    value = run(tmp_path, call, 4096)
    assert value.status == "passed" and value.minimum_ns == 2001
    assert call.numbers == [4096] * 25 and call.checks == 2


@pytest.mark.parametrize("ns", [1999, 2000])
def test_first_short_repeat_stops_after_verifying_outputs(tmp_path, ns):
    call = Script([1900] * 5 + [2300, ns, 9000])
    value = run(tmp_path, call, 512)
    assert value.status == "short" and value.minimum_ns == ns
    assert len(call.numbers) == 7 and call.checks == 1


@pytest.mark.parametrize(
    "change",
    [
        dict(switches=1),
        dict(sibling_ticks=1),
        dict(status=1),
        dict(cpu_after=0),
        dict(pinned_before=False),
    ],
)
def test_bad_native_block_cannot_advance_trial(tmp_path, change):
    call = Script([1] * 3, **change)
    path = tmp_path / "events"
    with pytest.raises(ValueError):
        rules.run(path, ITEM, DIGEST, CLOCK, call)
    assert call.numbers == [1] and rules.journal(path)[0] == 1
    with pytest.raises(ValueError):
        rules.replay(path, ITEM, DIGEST, CLOCK)
    with pytest.raises(FileExistsError):
        rules.run(path, ITEM, DIGEST, CLOCK, call)


def test_guard_failure_cannot_qualify(tmp_path):
    call = Script([5000] * 3)

    def fail(_):
        raise ValueError("damaged guard")

    call.batch.verify = fail
    path = tmp_path / "events"
    with pytest.raises(ValueError, match="guard"):
        rules.run(path, ITEM, DIGEST, CLOCK, call)
    assert rules.journal(path)[0] == 1
    with pytest.raises(ValueError):
        rules.replay(path, ITEM, DIGEST, CLOCK)


def test_no_missing_or_duplicate_evidence(tmp_path):
    run(tmp_path, Script([5000] * 3))
    path = tmp_path / "events"
    original = path.read_text().splitlines()
    assert json.loads(original[-1])["event"] == "verified"
    with pytest.raises(ValueError):
        rules.replay(path, ITEM, "9" * 64, CLOCK)
    for changed in [
        original[:-1],
        original + [original[-1]],
        original[1:],
        original[:1] + original[2:],
    ]:
        path.write_text("\n".join(changed) + "\n")
        with pytest.raises(ValueError):
            rules.replay(path, ITEM, DIGEST, CLOCK)


def test_unapproved_number_is_rejected_before_debit(tmp_path):
    for bad in (0, True, 1.0, 12, 8192):
        with pytest.raises(ValueError):
            rules.run(tmp_path / "events", ITEM, DIGEST, CLOCK, Script([]), bad)
    assert not (tmp_path / "events").exists()
