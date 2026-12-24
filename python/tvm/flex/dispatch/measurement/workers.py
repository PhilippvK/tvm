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

"""Bounded compiler processes and a single pinned, stateful measurement worker."""

from functools import lru_cache
import json
import os
import signal
import time

from tvm.contrib.popen_pool import PopenWorker
from tvm.flex._schema import canonical_json

from . import artifacts, host, native, protocol as p, records, sampling, workspace as w


class _Deadline(BaseException):
    # TimeoutError is an IOError. PopenWorker.recv interprets it as a dead child.
    pass


def _expired(*_):
    raise _Deadline


class Process:
    """One local interpreter. A crash or deadline cannot restart the same worker."""

    def __init__(self, *, pinned=False):
        self.pinned = pinned
        self.fresh = True
        self.worker = PopenWorker()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()

    def stop(self):
        if self.worker is not None:
            self.worker.kill()
            self.worker = None

    def call(self, fn, *args, seconds):
        if self.worker is None:
            raise RuntimeError("process already stopped")
        if seconds <= 0:
            raise TimeoutError("expired wall budget")
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise RuntimeError("an existing timer would interfere with the deadline")
        handler = signal.signal(signal.SIGALRM, _expired)
        try:
            # Bound initialization, IPC and blocked native calls from the parent.
            # Do not start a timeout thread on the measured core.
            signal.setitimer(signal.ITIMER_REAL, seconds)
            allowed = os.sched_getaffinity(0)
            try:
                if self.fresh and self.pinned:
                    os.sched_setaffinity(0, {p.CPU})
                self.worker.send(fn, args=args)
            finally:
                if self.fresh and self.pinned:
                    os.sched_setaffinity(0, allowed)
            self.fresh = False
            return self.worker.recv()
        except _Deadline as err:
            self.stop()
            raise TimeoutError("pilot subprocess exceeded its deadline") from err
        except (TimeoutError, ChildProcessError, KeyboardInterrupt):
            self.stop()
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)


@lru_cache(maxsize=1)
def _domain(root, preflight):
    domain = w.read_contract(root)
    if (domain.run == w.CHECK) != preflight or canonical_json(host.toolchain()) != canonical_json(
        domain.toolchain
    ):
        raise ValueError("unapproved measurement domain or toolchain")
    return domain


@lru_cache(maxsize=4)
def _study(root, backend, mode, preflight):
    return w.prepare(root, _domain(root, preflight), backend, mode)


def _admitted(root):
    host.assert_worker()
    domain = _domain(root, False)
    host.Admission(**domain.host["admission"]).require()
    if host.policy() != domain.host["policy"]:
        raise ValueError("changed frequency policy")
    return domain


@lru_cache(maxsize=1)
def _bridge(root):
    path = root / "bridge.so"
    w.match(root / "bridge.json", {"sha256": artifacts.digest(path)})
    return native.Bridge(path)


def start(root, preflight=False):
    """Exercise the same pool, planner and bridge startup before charging any attempts."""
    if preflight:
        host.assert_worker()
        w.verify_check(root, _domain(root, True).toolchain)
    else:
        _admitted(root)
    for backend, mode in w.CONDITIONS:
        _study(root, backend, mode, preflight)
    _bridge(root)
    host.assert_worker()
    return os.getpid()


def clock(root):
    _admitted(root)
    w.save(root / "clock-debit.json", {"reads": p.CLOCK_READS, "pid": os.getpid()})
    value = _bridge(root).resolution()
    w.save(root / "clock.json", value)


def read_clock(root):
    path = root / "clock.json"
    value = p.Clock(**json.loads(path.read_text()))
    w.match(path, value)
    return value


def trace(root, item, calibrate=False):
    key = "calibrate-" + item.group if calibrate else item.key
    return root / "raw" / f"{key}.jsonl"


def calibration(root, item):
    path = root / "calibration" / f"{item.group}.json"
    cal = records.Calibration.from_json(path.read_text())
    if (
        cal.item != p.anchor(item.backend, item.boundary)
        or cal.binary != w.binary(root, cal.item).sha256
    ):
        raise ValueError("incorrect calibration program")
    sampling.verify_trace(trace(root, item, True), cal)
    cal.count(read_clock(root))
    return cal


def entries(root, backend, mode):
    """Load only this condition's scheduled history, in its original paid order."""
    rows = []
    for item in p.order():
        if not item.candidate or (item.backend, item.label) != (backend, mode):
            continue
        row = records.Outcome.from_json((root / "outcomes" / f"{item.key}.json").read_text())
        if row.item != item or (row.binary and row.binary != w.binary(root, item)):
            raise ValueError("changed attempt or binary")
        if not row.reason:
            sampling.verify_trace(trace(root, item), row.observation)
        rows.append(row)
    return tuple(rows)


def frozen(root, study, item):
    """Only the independently audited pre-graph assignments may be used for lowering."""
    key = f"{item.backend}-{item.label}"
    database = root / "databases" / key
    seal = json.loads((root / "frozen.json").read_text())
    if seal.get(key) != artifacts.digest(database / "report.json"):
        raise ValueError("winner not frozen before held-out sampling")
    candidate = p.Item(item.backend, "scheduled", item.label, 1)
    report = records.audit(
        database,
        study,
        entries(root, item.backend, item.label),
        read_clock(root),
        calibration(root, candidate),
    )
    return report, database


def build(root, item):
    """An ordinary build can reuse a compiler. Each winner uses a fresh process."""
    if host.PAIR.intersection(os.sched_getaffinity(0)):
        raise ValueError("compiler overlaps the worker core")
    study = _study(root, item.backend, w.partition(item), False)
    kwargs = {}
    if item.boundary == "graph" and item.label in p.PARTITIONS:
        report, database = frozen(root, study, item)
        kwargs = {"report": report, "database": database}
    program = artifacts.build(w.path(root, item), study, item, **kwargs)
    w.store(root, program)
    return os.getpid()


def execute(root, item, calibrate):
    """Only called in the pinned worker. Log partial costs even on a failed check."""
    _admitted(root)
    w.match(root / "worker.json", {"pid": os.getpid()})
    if item.boundary == "graph" and not (root / "frozen.json").is_file():
        raise ValueError("held-out graphs require frozen assignments")
    path = trace(root, item, calibrate)
    clock_value = read_clock(root)
    study = _study(root, item.backend, w.partition(item), False)
    binary = w.binary(root, item)
    costs = {"pid": os.getpid(), "start_ns": time.monotonic_ns()}
    before = native.sibling_ticks()
    call = None
    try:
        call = artifacts.load(w.path(root, item), binary, study, item, _bridge(root), costs=costs)
        if calibrate:
            result = sampling.calibrate(path, item, binary, call, clock_value)
        else:
            result = sampling.observe(
                path, item, binary, call, clock_value, calibration(root, item)
            )
        sampling.verify_trace(path, result)
        _admitted(root)
    finally:
        costs["stop_ns"] = time.monotonic_ns()
        costs["sibling_ticks"] = native.sibling_ticks() - before
        costs["reset_ns"] = call.reset_ns if call is not None else None
        w.save(root / "costs" / f"{path.stem}.json", costs)
    if costs["sibling_ticks"]:
        raise ValueError("competing work on reserved sibling")
    if calibrate:
        w.save(root / "calibration" / f"{item.group}.json", result)
    else:
        w.save(root / "raw" / f"{item.key}.json", result)


def check_start(workspace, root):
    """Rehearse the full worker startup in an untimed domain, without kernel calls."""
    root = root.resolve()
    tools = host.toolchain()
    host.require_policy(tools)
    proof = w.verify_check(root, tools)
    with host.reserve(workspace), Process(pinned=True) as worker:
        pid = worker.call(start, root, True, seconds=p.BUILD_SECONDS)
        mask = worker.call(os.sched_getaffinity, 0, seconds=p.BUILD_SECONDS)
        if mask != {p.CPU}:
            raise ValueError("worker lost its pin after initialization")
    return {
        "preflight": proof["check"],
        "pid": pid,
        "cpus": tuple(sorted(mask)),
        "plans": len(proof["plans"]),
        "tvm_bind_threads": tools["tvm_bind_threads"],
        "threads": tools["threads"],
    }
