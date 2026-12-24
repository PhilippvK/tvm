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

"""Operations restricted to the single pinned measurement worker."""

import os
import time

from .. import artifacts, host, native, protocol as p, workers, workspace as w
from . import deployment as dep, rules


def _worker(root):
    domain = dep.admitted(root)
    w.match(root / "worker.json", dict(pid=os.getpid(), mask=(p.CPU,)))
    return domain


def clock(root):
    if _worker(root).run != dep.WINDOW:
        raise ValueError("preflight cannot take a clock reading")
    w.save(root / "clock-debit.json", dict(pid=os.getpid(), reads=p.CLOCK_READS))
    value = dep.bridge(root).resolution()
    _worker(root)
    w.save(root / "clock.json", value)


def trace(root, item, phase):
    return root / "raw" / f"{item.key}-{phase}.jsonl"


def step(root, item, phase):
    return root / "steps" / f"{item.key}-{phase}"


def execute(root, item, phase):
    """Check all program evidence before loading. Keep overhead outside timed blocks."""
    domain = _worker(root)
    preflight = domain.run == dep.PREFLIGHT
    if item not in rules.ANCHORS or phase not in (("check",) if preflight else ("probe", "verify")):
        raise ValueError("invalid calibration operation")
    folder = step(root, item, phase)
    binary = w.binary(root, item)
    w.match(folder / "request.json", dict(item=item.key, phase=phase, binary=binary.sha256))
    # A second call cannot repeat a phase, even before a block is debited.
    w.save(folder / "started.json", dict(pid=os.getpid()))
    if not preflight:
        clock_value = workers.read_clock(root)
    count = None
    if phase == "verify":
        frozen, _ = rules.replay(trace(root, item, "probe"), item, binary.sha256, clock_value)
        w.match(step(root, item, "probe") / "decision.json", frozen)
        if frozen.status != "frozen":
            raise ValueError("no qualifying count")
        count = frozen.count

    costs = dict(pid=os.getpid(), start_ns=time.monotonic_ns())
    before = native.sibling_ticks() if not preflight else None
    call = None
    try:
        call = artifacts.load(
            w.path(root, item),
            binary,
            dep.study(root, item.backend),
            item,
            dep.bridge(root),
            costs=costs,
        )
        if preflight:
            call.check()
            result = dict(pid=os.getpid(), calls=1, binary=binary.sha256, verified=True)
        else:
            path = trace(root, item, phase)
            result = rules.run(path, item, binary.sha256, clock_value, call, count)
            if result != rules.replay(path, item, binary.sha256, clock_value, count)[0]:
                raise ValueError("different decision on replay")
        _worker(root)
    finally:
        costs["stop_ns"] = time.monotonic_ns()
        costs["reset_ns"] = call.reset_ns if call is not None else None
        costs["sibling_ticks"] = native.sibling_ticks() - before if before is not None else None
        w.save(root / "costs" / f"{item.key}-{phase}.json", costs)
    if costs["sibling_ticks"]:
        raise ValueError("competing work on reserved sibling")
    if preflight:
        w.save(root / "checks" / (item.key + ".json"), result)
    else:
        w.save(folder / "decision.json", result)
    return result
