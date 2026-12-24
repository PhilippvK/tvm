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

"""One serial, non-resumable pilot window. No operation creates a replacement trial."""

from pathlib import Path
import time

from . import artifacts, host, native, pilot, protocol as p, records, workers, workspace as w


def _detail(phase, error):
    return f"{phase}/{type(error).__name__}: {str(error)[-512:]}"


def _us(start):
    return (time.monotonic_ns() - start) / 1000


class Run:
    """Single writer. Charge in queue order, then project the journal onto four ledgers."""

    def __init__(self, root, begin):
        self.root = root
        self.begin = begin
        self.studies = {}
        self.charged = []
        self.completed = set()
        self.failed = 0
        self.pending = {}
        self.builds = {}
        self.calibrated = {}
        self.blocked = {}
        self.stopped = None
        self.winners = {}

    def limit(self, seconds):
        left = p.WALL_SECONDS - _us(self.begin) / 1e6
        if left <= 0:
            raise TimeoutError("pilot wall budget exhausted")
        return min(left, seconds)

    def setup(self, contract):
        start = time.monotonic_ns()
        native.compile_bridge(self.root / "bridge.so")
        w.save(self.root / "bridge.json", {"sha256": artifacts.digest(self.root / "bridge.so")})
        costs = {"bridge_us": _us(start), "plans": {}}
        for b, m in w.CONDITIONS:
            self.limit(p.WALL_SECONDS)
            packing = {}
            start = time.monotonic_ns()
            self.studies[b, m] = w.prepare(self.root, contract, b, m, publish=True, packing=packing)
            costs["plans"][f"{b}-{m}"] = {"setup_us": _us(start), "physical_packing_ns": packing}
        w.save(self.root / "setup.json", costs)

    def charge(self, item):
        self.limit(p.WALL_SECONDS)
        index = len(self.charged)
        if index >= len(p.order()) or p.order()[index] != item:
            raise ValueError("submission order or budget changed")
        start = time.monotonic_ns()
        w.save(
            self.root / "charges" / f"{item.key}.json",
            {"item": item, "ordinal": index + 1, "start_ns": start},
        )
        self.pending[item] = start
        self.charged.append(item)

    def compile(self, item, builder):
        origin = artifacts.origin(item)
        if origin.key in self.builds:
            return
        if item not in self.pending:
            raise ValueError("build requires a charged item")
        start = time.monotonic_ns()
        pid = reason = None
        try:
            pid = builder.call(
                workers.build, self.root, origin, seconds=self.limit(p.BUILD_SECONDS)
            )
            binary = w.binary(self.root, item)
            study = self.studies[item.backend, w.partition(item)]
            artifacts.validate(w.path(self.root, item), binary, study, item)
        except Exception as err:
            reason = _detail("build", err)
            if isinstance(err, (ChildProcessError, TimeoutError)):
                self.stopped = reason
        info = {"owner": item.key, "compile_us": _us(start), "pid": pid, "reason": reason}
        self.builds[origin.key] = info
        w.save(self.root / "costs" / f"build-{origin.key}.json", info)

    def finish(self, item, *, reason=None, run_us=0):
        if item not in self.pending:
            raise ValueError("unpaid or finished observation")
        info = self.builds.get(artifacts.origin(item).key)
        binary = obs = None
        compile_us = 0
        if info:
            compile_us = info["compile_us"] if info["owner"] == item.key else 0
            reason = info["reason"] or reason
            if not info["reason"]:
                binary = w.binary(self.root, item)
        if not reason:
            obs = p.Observation.from_json((self.root / "raw" / f"{item.key}.json").read_text())
        result = records.Outcome(
            item, binary, obs, reason, compile_us, run_us, _us(self.pending[item]), time.time_ns()
        )
        if not reason:
            result.samples(workers.read_clock(self.root), self.calibrated[item.group])
        w.save(self.root / "outcomes" / f"{item.key}.json", result)
        self.pending.pop(item)
        self.completed.add(item)
        self.failed += int(reason is not None)
        return result

    def cancel(self, reason):
        """Leave unsubmitted items unused. Persist failures for every charge that remains."""
        for item in tuple(self.pending):
            self.finish(item, reason=reason)

    def build_queue(self, builder):
        # Slot 19 is the calibration reference. Build once in the declared order,
        # without borrowing a candidate from a later position or another condition.
        for item in p.order():
            if self.stopped or item.boundary == "graph":
                break
            self.charge(item)
            self.compile(item, builder)

    def _invoke(self, worker, item, calibrate):
        start = time.monotonic_ns()
        label = "calibration" if calibrate else "observation"
        reason = None
        try:
            worker.call(
                workers.execute,
                self.root,
                item,
                calibrate,
                seconds=self.limit(p.OBSERVATION_SECONDS),
            )
        except Exception as err:
            reason = _detail(label, err)
            self.blocked[item.group] = reason
            # A local resolution shortfall stops its comparison. Lost core ownership,
            # clock, worker or correctness destroys confidence in the rest of the window.
            if not (isinstance(err, ValueError) and "insufficient timer resolution" in str(err)):
                self.stopped = reason
        return _us(start), reason

    def _ensure_count(self, worker, item):
        if item.group in self.calibrated or item.group in self.blocked:
            return
        anchor = p.anchor(item.backend, item.boundary)
        info = self.builds[anchor.key]
        if info["reason"]:
            self.blocked[item.group] = "unavailable calibration anchor"
            return
        elapsed, reason = self._invoke(worker, anchor, True)
        w.save(
            self.root / "costs" / f"group-{item.group}.json",
            {"effort_us": elapsed, "reason": reason},
        )
        if not reason:
            self.calibrated[item.group] = workers.calibration(self.root, anchor)

    def _sample(self, worker, item):
        if self.builds[artifacts.origin(item).key]["reason"]:
            self.finish(item)
            return
        self._ensure_count(worker, item)
        if item.group in self.blocked:
            self.finish(item, reason=f"comparison stopped/{self.blocked[item.group]}")
            return
        elapsed, reason = self._invoke(worker, item, False)
        self.finish(item, reason=reason, run_us=elapsed)

    def sample_queue(self, worker):
        for item in tuple(self.pending):
            if self.stopped:
                self.cancel(self.stopped)
                return
            self._sample(worker, item)

    def freeze(self):
        if self.pending or len(self.charged) != 98:
            raise ValueError("unresolved or missing pre-graph charges")
        clock = workers.read_clock(self.root)
        for (backend, mode), study in self.studies.items():
            self.limit(p.WALL_SECONDS)
            entries = workers.entries(self.root, backend, mode)
            key = f"{backend}-{mode}"
            database = self.root / "databases" / key
            group = f"{backend}-scheduled"
            report = records.freeze(database, study, entries, clock, self.calibrated.get(group))
            complete = report.progress.completed == 20 and group not in self.blocked
            self.winners[key] = artifacts.digest(database / "report.json") if complete else None
        w.save(self.root / "frozen.json", self.winners)
        w.save(
            self.root / "barrier.json",
            {
                "sha256": artifacts.digest(self.root / "frozen.json"),
                "stamp_ns": time.monotonic_ns(),
            },
        )

    def graphs(self, worker):
        if self.stopped:
            return
        w.match(self.root / "frozen.json", self.winners)
        for item in p.order():
            if item.boundary != "graph":
                continue
            self.charge(item)
            if item.label in p.PARTITIONS:
                if not self.winners[f"{item.backend}-{item.label}"]:
                    self.finish(item, reason="incomplete scheduled comparison")
                    continue
                with workers.Process() as clean:
                    self.compile(item, clean)
            if not self.stopped:
                self._sample(worker, item)
            if self.stopped:
                self.cancel(self.stopped)
                break

    def execute(self, allowed):
        # Prove the worker can retain its mask through pool and study initialization
        # before any candidate is submitted. Keep this same process for every call.
        with workers.Process(pinned=True) as worker:
            pid = worker.call(workers.start, self.root, seconds=self.limit(p.BUILD_SECONDS))
            w.save(self.root / "worker.json", {"pid": pid})
            with workers.Process() as builder:
                self.build_queue(builder)
            if self.stopped:
                self.cancel(self.stopped)
                return
            reading = host.probe(allowed)
            w.save(self.root / "before-clock.json", reading)
            reading.require()
            worker.call(workers.clock, self.root, seconds=self.limit(p.OBSERVATION_SECONDS))
            self.sample_queue(worker)
            self.freeze()
            self.graphs(worker)

    def summary(self):
        return {
            "elapsed_us": _us(self.begin),
            "charged": len(self.charged),
            "terminal": len(self.completed),
            "failed": self.failed,
            "unused": len(p.order()) - len(self.charged),
            "blocked": self.blocked,
            "stopped": self.stopped,
            "winners": self.winners,
        }


def launch(workspace, proof, fixture):
    """Check admission before creating the fixed one-window directory."""
    workspace = Path(workspace).resolve()
    root = workspace / "measured"
    if root.exists():
        raise FileExistsError("pilot already started, never resume or repeat")
    with host.reserve(workspace) as allowed:
        reading = host.probe(allowed)
        reading.require()
        tools = host.toolchain()
        check = w.verify_check(Path(proof), tools)
        host.require_policy(tools)
        begin = time.monotonic_ns()
        config = {
            "admission": reading.to_dict(),
            "policy": host.policy(),
            "begin_ns": begin,
            "timestamp_ns": time.time_ns(),
            "preflight": check["check"],
        }
        contract = p.Contract("host-serial-1", config, tools, pilot.QUEUE)
        w.initialize(root, contract, fixture)
        run = Run(root, begin)
        try:
            if w.inputs(root) != check["inputs"]:
                raise ValueError("fixture differs from the preflight")
            run.setup(contract)
            run.execute(allowed)
            run.limit(p.WALL_SECONDS)
        except BaseException as err:
            run.stopped = _detail("window", err)
            run.cancel(run.stopped)
            raise
        finally:
            w.save(root / "end.json", run.summary())
    return root
