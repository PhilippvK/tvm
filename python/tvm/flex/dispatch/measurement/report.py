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

"""Audit an existing window and summarize observations without any new launches."""

import json
from pathlib import Path
import statistics

from tvm.flex._schema import canonical_json

from . import artifacts, host, protocol as p, records, sampling, workers, workspace as w


def describe(samples):
    if len(samples) != p.REPEATS or any(x <= 0 for x in samples):
        raise ValueError("the descriptive summary requires every successful repeat")
    us = tuple(t * 1e6 for t in samples)
    return dict(
        mean_us=statistics.fmean(us),
        median_us=statistics.median(us),
        sd_us=statistics.stdev(us),
        min_us=min(us),
        max_us=max(us),
        run_secs=samples,
    )


def _delta(left, right):
    return None if left is None or right is None else left - right


def pairs(costs):
    """Match the same scheduled TIR within each backend. Never pool partitions."""

    def pair(backend, slot):
        values = [costs.get(p.Item(backend, "scheduled", mode, slot).key) for mode in p.PARTITIONS]
        return dict(
            slot=slot,
            separate_us=values[0],
            union_us=values[1],
            union_minus_separate_us=_delta(values[1], values[0]),
        )

    return {b: [pair(b, i) for i in range(1, 21)] for b in p.BACKENDS}


def _comparison(serial, graph):
    return {"serial_us": serial, "graph_us": graph, "graph_minus_serial_us": _delta(graph, serial)}


def controls(costs, backend):
    out = {}
    for name in p.CONTROLS:
        calls = [costs.get(p.Item(backend, "scheduled", name, i).key) for i in range(3)]
        serial = sum(calls) if None not in calls else None
        graph = costs.get(p.Item(backend, "graph", name).key)
        out[name] = dict(_comparison(serial, graph), calls_us=calls)
    return out


def _json(path):
    value = json.loads(path.read_text())
    w.match(path, value)
    return value


def inventory(root):
    """Interruptions consume their charged prefix. Never write or complete a partial trial."""
    paths = {file.stem for file in (root / "charges").glob("*.json")}
    charged = p.order()[: len(paths)]
    if paths != {i.key for i in charged}:
        raise ValueError("charges must form an ordered prefix")
    previous = -1
    for ordinal, item in enumerate(charged, 1):
        info = _json(root / "charges" / f"{item.key}.json")
        if (
            info["ordinal"] != ordinal
            or info["item"] != item.to_dict()
            or info["start_ns"] < previous
        ):
            raise ValueError("changed charge or order")
        previous = info["start_ns"]
    done = {file.stem for file in (root / "outcomes").glob("*.json")}
    if not done.issubset(paths):
        raise ValueError("outcome without a charge")
    unfinished = [i.key for i in charged if i.key not in done]
    debits = blocks = 0
    partial = []
    groups = {
        "calibrate-" + item.group
        for item in charged
        if p.anchor(item.backend, item.boundary) == item
    }
    for path in sorted((root / "raw").glob("*.jsonl")):
        if path.stem not in paths | groups:
            raise ValueError("unpaid raw log")
        cal = path.stem in groups
        physical = checks = 0
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                partial.append(path.name)
                continue
            row = json.loads(line)
            if row["event"] == "debit":
                number = row["number"]
                if number not in p.COUNTS:
                    raise ValueError("invalid call debit")
                debits += number
                if row["phase"] == "block":
                    blocks += 1
                    physical += 1
                elif row["phase"] in ("before", "after") and number == 1:
                    checks += 1
                else:
                    raise ValueError("unrecognized boundary call")
                if physical > (len(p.COUNTS) if cal else p.WARMUP + p.REPEATS) or checks > (
                    0 if cal else 2
                ):
                    raise ValueError("per-item call budget exceeded")
    if debits > p.call_limit() or blocks > len(p.order()) * (p.WARMUP + p.REPEATS) + len(
        p.BACKENDS
    ) * len(p.BOUNDARIES) * len(p.COUNTS):
        raise ValueError("call budget exceeded")
    end = root / "end.json"
    wall = _json(end) if end.is_file() else None
    if wall is not None and (
        wall["charged"] != len(paths)
        or wall["terminal"] != len(done)
        or wall["unused"] != len(p.order()) - len(paths)
    ):
        raise ValueError("wall summary disagrees with durable charges")
    return dict(
        terminal=end.is_file(),
        charged=len(paths),
        outcomes=len(done),
        unfinished=unfinished,
        unused=len(p.order()) - len(paths),
        candidate_attempts=sum(i.candidate for i in charged),
        debited_calls=debits,
        debited_blocks=blocks,
        truncated_logs=partial,
        wall=wall,
    )


def _worker_cost(root, stem, pid):
    cost = _json(root / "costs" / f"{stem}.json")
    if cost["pid"] != pid or cost["sibling_ticks"] or cost["stop_ns"] < cost["start_ns"]:
        raise ValueError("invalid worker or placement evidence")
    return cost


def _graph(binary, selection, study):
    """Match the compiler's code identity, including layout, ABI and scheduled TIR."""
    from ..model import _digest

    tasks = {t.id: t for t in study.planner.extraction.study.tasks}
    assignments = selection.result.assignments
    imports = {}
    graph = binary.graph
    if (
        len(graph.invocations) != 3
        or len(graph.outputs) != 4
        or graph.outputs[0] != graph.outputs[3]
    ):
        raise ValueError("changed executor boundaries")
    for step in graph.invocations:
        a = assignments[step.call]
        task = tasks[a.task]
        code = _digest(
            "code", (task.tir, task.abi, task.kernel, task.options, selection.scheduled[a.record])
        )
        if (step.variant, step.task, step.record, step.code) != (a.variant, a.task, a.record, code):
            raise ValueError("wrong graph assignment or scheduled code")
        if task.kernel:
            (matched,) = tuple(k for k in study.contract.kernels if k.id == task.kernel.id)
            imports[matched.id] = matched
    if binary.imports != tuple(imports[k] for k in sorted(imports)):
        raise ValueError("wrong winner imports")


def _condition(root, backend, mode, study, clock, cal, seal, rows, baseline, costs):
    key = f"{backend}-{mode}"
    database = root / "databases" / key
    paid = workers.entries(root, backend, mode)
    report = records.audit(database, study, paid, clock, cal)
    expected = (
        artifacts.digest(database / "report.json") if report.progress.completed == 20 else None
    )
    if seal[key] != expected:
        raise ValueError("unverified winner or incomplete coverage")
    result = {
        "progress": report.progress,
        "coverage": report.coverage,
        "rejections": report.plan.manifest.excluded,
        "report": seal[key],
        "comparison": None,
    }
    if expected:
        selection = report.selection
        serial = selection.result.estimate.total_us
        item = p.Item(backend, "graph", mode)
        row = rows[item.key]
        graph = None
        if not row.reason:
            _graph(row.binary, selection, study)
            graph = costs.get(item.key)
        result["assignments"] = selection.result.assignments
        result["comparison"] = _comparison(serial, graph)
        both = all(
            c["serial_us"] is not None and c["graph_us"] is not None for c in baseline.values()
        )
        if both and graph is not None:
            result["graph_minus_control_us"] = {
                k: graph - v["graph_us"] for k, v in baseline.items()
            }
    return result


def _audit(root, domain, info):
    """Reconstruct the native evidence using this release, without loading its binaries."""
    clock = workers.read_clock(root)
    pid = _json(root / "worker.json")["pid"]
    w.match(root / "clock-debit.json", {"pid": pid, "reads": p.CLOCK_READS})
    w.match(root / "bridge.json", {"sha256": artifacts.digest(root / "bridge.so")})
    seal = _json(root / "frozen.json")
    barrier = _json(root / "barrier.json")
    if seal != info["wall"]["winners"] or barrier["sha256"] != artifacts.digest(
        root / "frozen.json"
    ):
        raise ValueError("changed graph freeze")
    studies = {(b, m): w.prepare(root, domain, b, m) for b, m in w.CONDITIONS}
    calibrations = {}
    results = {}
    rows = {}
    costs = {}
    binaries = {}
    cursor = 0
    active = set()
    pids = set()
    for item in p.order():
        row = records.Outcome.from_json((root / "outcomes" / f"{item.key}.json").read_text())
        if row.item != item:
            raise ValueError("outcome order changed")
        rows[item.key] = row
        study = studies[item.backend, w.partition(item)]
        result = {
            "binary": None,
            "failure": row.reason,
            "compile_us": row.compile_us,
            "run_us": row.run_us,
            "charge_to_finish_us": row.wall_us,
            "timestamp_ns": row.timestamp_ns,
        }
        results[item.key] = result
        if row.binary:
            program = w.binary(root, item)
            if program != row.binary:
                raise ValueError("outcome binary changed")
            artifacts.validate(w.path(root, item), program, study, item)
            binaries[program.item] = program
            result["binary"] = program.item
            build = _json(root / "costs" / f"build-{program.item}.json")
            if (
                build["reason"]
                or build["pid"] == pid
                or row.compile_us != (build["compile_us"] if build["owner"] == item.key else 0)
            ):
                raise ValueError("wrong build effort or process")
            if item.boundary == "graph" and item.label in p.PARTITIONS:
                if build["pid"] in pids:
                    raise ValueError("winner did not use a fresh compiler")
            pids.add(build["pid"])
        if row.reason:
            continue
        if item.group not in active:
            cal = workers.calibration(root, item)
            start = _worker_cost(root, "calibrate-" + item.group, pid)
            calibrations[item.group] = dict(calibration=cal, count=cal.count(clock), effort=start)
            active.add(item.group)
            if start["start_ns"] < cursor or (item.boundary == "graph") != (
                start["start_ns"] >= barrier["stamp_ns"]
            ):
                raise ValueError("calibration order changed")
            cursor = start["stop_ns"]
        cal = calibrations[item.group]["calibration"]
        sampling.verify_trace(workers.trace(root, item), row.observation)
        w.match(root / "raw" / f"{item.key}.json", row.observation)
        details = _worker_cost(root, item.key, pid)
        if details["start_ns"] < cursor or (item.boundary == "graph") != (
            details["start_ns"] >= barrier["stamp_ns"]
        ):
            raise ValueError("realized measurement order or freeze changed")
        cursor = details["stop_ns"]
        sample = describe(row.samples(clock, cal))
        result.update(stats=sample, effort=details)
        if item.group not in info["wall"]["blocked"]:
            costs[item.key] = sample["mean_us"]
    if sum(bool(r.reason) for r in rows.values()) != info["wall"]["failed"]:
        raise ValueError("failed outcome count changed")
    baseline = {b: controls(costs, b) for b in p.BACKENDS}
    conditions = {}
    for (backend, mode), study in studies.items():
        group = f"{backend}-scheduled"
        cal = calibrations.get(group, {}).get("calibration")
        conditions[f"{backend}-{mode}"] = _condition(
            root, backend, mode, study, clock, cal, seal, rows, baseline[backend], costs
        )
    return {
        "contract": domain,
        "accounting": info,
        "clock": clock,
        "calibrations": calibrations,
        "conditions": conditions,
        "observations": results,
        "binaries": binaries,
        "paired": pairs(costs),
        "controls": baseline,
        "setup": _json(root / "setup.json"),
        "costs": {path.stem: _json(path) for path in sorted((root / "costs").glob("*.json"))},
    }


def read(root):
    """Public reporting rejects untimed or test-only identities and never writes a record."""
    root = Path(root).resolve()
    domain = w.read_contract(root)
    if domain.run != "host-serial-1" or "preflight" not in domain.host:
        raise ValueError("only a measured deployment can be reported")
    info = inventory(root)
    failed = {}
    for path in sorted((root / "outcomes").glob("*.json")):
        row = records.Outcome.from_json(path.read_text())
        if row.reason:
            failed[path.stem] = row.reason
    if info["terminal"] and info["wall"]["failed"] != len(failed):
        raise ValueError("failure count differs from the wall summary")
    if (
        not info["terminal"]
        or info["unfinished"]
        or info["unused"]
        or info["truncated_logs"]
        or info["wall"]["stopped"]
    ):
        return {"contract": domain, "accounting": info, "failures": failed, "comparisons": None}
    host.Admission(**domain.host["admission"]).require()
    if any(v != "1" for v in domain.toolchain["threads"].values()):
        raise ValueError("unexpected worker thread budget")
    host.Admission(**_json(root / "before-clock.json")).require()
    if info["wall"]["elapsed_us"] > p.WALL_SECONDS * 1e6:
        raise ValueError("pilot exceeded wall budget")
    if canonical_json(domain.toolchain) != canonical_json(host.toolchain()):
        raise ValueError("report requires the exact measured release")
    return _audit(root, domain, info)
