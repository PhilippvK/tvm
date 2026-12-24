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

"""Bounds and evidence requirements of the serial host pilot."""

from collections import Counter
from dataclasses import replace
import json

import pytest

from tvm.flex.dispatch.measurement import protocol as p


def block(ns=22000, number=16, **kwargs):
    return replace(p.Block(number, ns, 1, 1, True, True, 0, 0, 0), **kwargs)


def test_order_and_budget():
    plan = p.order()
    assert plan == p.order() and len(plan) == len(set(plan)) == 106
    assert Counter(o.boundary for o in plan) == {"scheduled": 92, "tile": 6, "graph": 8}
    assert [o.boundary for o in plan[-8:]] == ["graph"] * 8
    for backend in p.BACKENDS:
        for mode in p.PARTITIONS:
            assert [
                o.index
                for o in plan
                if o.backend == backend and o.label == mode and o.boundary == "scheduled"
            ] == list(range(1, 21))
        for boundary in p.BOUNDARIES:
            assert p.anchor(backend, boundary) in plan
        for i in range(3):
            assert [
                o.label
                for o in plan
                if o.boundary == "scheduled"
                and o.backend == backend
                and o.index == i
                and o.label in p.CONTROLS
            ] == list(p.CONTROLS[:: (-1) ** i])
    assert p.call_limit() == 681678
    assert p.WALL_SECONDS == 10800


def test_resolution_and_calibration():
    timer = p.Clock(1, 13, 1000)
    assert timer.threshold_ns == 13000
    assert p.choose_count(timer, [block(13000, 1), block(13001, 2)]) == 2
    assert p.choose_count(timer, [block(100, 1)]) is None
    with pytest.raises(ValueError, match="sequence"):
        p.choose_count(timer, [block(10, 2)])
    with pytest.raises(ValueError, match="stopped"):
        p.choose_count(timer, [block(18000, 1), block(40000, 2)])
    with pytest.raises(ValueError, match="resolution"):
        p.choose_count(timer, [block(100, n) for n in p.COUNTS])
    for args in ((0, 1, 1000), (1, 0, 1000), (1, 10, 1001)):
        with pytest.raises(ValueError):
            p.Clock(*args)


def test_raw_samples_are_derived_only_from_complete_checks():
    timer = p.Clock(1, 13, 1000)
    blocks = tuple([block(100)] * 5 + [block(32000 + i) for i in range(20)])
    result = p.Observation(p.order()[0].key, "a" * 64, 16, blocks, True, True)
    assert p.Observation.from_json(result.to_json()) == result
    samples = result.samples(timer)
    assert len(samples) == 20 and samples[0] == 2e-6
    assert samples[-1] == 32019 / 16e9
    for changed in (
        replace(result, before=False),
        replace(result, after=False),
        replace(result, blocks=blocks[:-1]),
        replace(result, number=32),
    ):
        with pytest.raises(ValueError):
            changed.samples(timer)
    for bad in (
        block(ns=12999),
        block(cpu_after=0),
        block(pinned_before=False),
        block(status=2),
        block(sibling_ticks=1),
        block(switches=2),
    ):
        with pytest.raises(ValueError):
            replace(result, blocks=blocks[:-1] + (bad,)).samples(timer)
    with pytest.raises(ValueError):
        replace(result, blocks=(block(cpu_before=2),) + blocks[1:]).samples(timer)
    payload = json.loads(result.to_json())
    payload["samples"] = [0.000002] * 20
    with pytest.raises(ValueError):
        p.Observation.from_json(json.dumps(payload))


def test_measurement_contract_separates_condition_and_binary():
    contract = p.Contract(
        "new-run", {"cpu": "x", "turbo": False}, {"cc": "gcc", "lib": "a"}, "b" * 64
    )
    assert p.Contract.from_json(contract.to_json()) == contract
    assert contract.key != replace(contract, run="other").key
    assert contract.key != replace(contract, host={"cpu": "x", "turbo": True}).key
    assert len({contract.condition(b, m) for b in p.BACKENDS for m in p.PARTITIONS}) == 4
    with pytest.raises(ValueError):
        contract.condition("c", "synthetic")
    with pytest.raises(ValueError):
        p.Contract.from_json('{"version":1,"protocol":"synthetic-v1"}')
