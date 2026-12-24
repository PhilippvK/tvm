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

"""Exercise bounded calibration and observation logic without taking any timings."""

import json
from types import SimpleNamespace
import pytest

from tvm.flex.dispatch.measurement import protocol as p, sampling

CLOCK = p.Clock(1, 1, 1000)
ITEM = p.anchor("c", "scheduled")
BINARY = SimpleNamespace(sha256="b" * 64)


class Dummy:
    def __init__(self):
        self.calls = []
        self.batch = self
        self.checks = 0
        self.status = 0
        self.fail = None
        self.scale = 400

    def measure(self, n):
        self.calls.append(n)
        if self.fail == "interrupt":
            raise KeyboardInterrupt
        return p.Block(n, self.scale * n, 1, 1, True, True, self.status, 0, 0)

    def verify(self, n):
        assert self.calls[-1] == n
        if self.fail == "wrong":
            raise ValueError("guard")

    def check(self):
        self.checks += 1


def test_only_first_count_and_exact_raw_order(tmp_path):
    fn = Dummy()
    file = tmp_path / "cal.jsonl"
    cal = sampling.calibrate(file, ITEM, BINARY, fn, CLOCK)
    assert cal.count(CLOCK) == 4 and fn.calls == [1, 2, 4] and fn.checks == 0
    sampling.verify_trace(file, cal)
    with pytest.raises(FileExistsError):
        sampling.calibrate(file, ITEM, BINARY, fn, CLOCK)
    file = tmp_path / "timed.jsonl"
    obs = sampling.observe(file, ITEM, BINARY, fn, CLOCK, cal)
    assert fn.checks == 2 and fn.calls == [1, 2, 4] + [4] * 25
    assert obs.samples(CLOCK) == (4e-7,) * 20
    sampling.verify_trace(file, obs)
    file.write_text(file.read_text().replace('"elapsed_ns":1600', '"elapsed_ns":1601', 1))
    with pytest.raises(ValueError, match="trace"):
        sampling.verify_trace(file, obs)


@pytest.mark.parametrize("failure", ["wrong", "interrupt", "short", "launch"])
def test_failed_calls_leave_debit_and_partial_evidence(tmp_path, failure):
    fn = Dummy()
    cal = sampling.calibrate(tmp_path / "cal", ITEM, BINARY, fn, CLOCK)
    fn.fail = failure
    if failure == "short":
        fn.scale = 100
    if failure == "launch":
        fn.status = -1
    file = tmp_path / "raw"
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else ValueError):
        sampling.observe(file, ITEM, BINARY, fn, CLOCK, cal)
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    assert rows[-1]["event"] == ("debit" if failure == "interrupt" else "raw")
    assert len(fn.calls) == 3 + (6 if failure == "short" else 1)
    if failure == "launch":
        assert rows[-1]["block"]["status"] == -1
    with pytest.raises(FileExistsError):
        sampling.observe(file, ITEM, BINARY, fn, CLOCK, cal)
    assert fn.checks == 1


def test_insufficient_resolution_stops_at_256(tmp_path):
    fn = Dummy()
    fn.scale = 2
    with pytest.raises(ValueError, match="insufficient"):
        sampling.calibrate(tmp_path / "cal", ITEM, BINARY, fn, CLOCK)
    assert fn.calls == list(p.COUNTS)
