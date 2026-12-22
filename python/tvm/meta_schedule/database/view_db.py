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
"""MetaSchedule database reports and optional tensorization statistics."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics

from tvm.tir.analysis import estimate_tir_flops

from .records import Record, protect_output, read_records


def intrinsic_identity(name):
    """Decode registered WCA names; unknown intrinsics remain explicitly unknown."""
    match = re.fullmatch(r"dotp_(\d+)x([124])(?:_reduction)?", name)
    if match:
        return {"name": name, "channels": int(match[1]), "lanes": int(match[2])}
    match = re.fullmatch(r"cfu_(\d+)x", name)
    if match:
        return {"name": name, "channels": int(match[1]), "lanes": 1}
    return {"name": name, "channels": None, "lanes": None}


def trace_tensorization(trace):
    """Read original requests even when postprocessing removes their annotations.

    Never pop a TVM trace: doing so mutates the database record in memory.
    Keep every Tensorize instruction, including repeated/mixed block mappings.
    """
    instructions = (trace.as_json() if hasattr(trace, "as_json") else trace)[0]
    requested, applied = [], []
    before_postproc = True
    for kind, inputs, attrs, _ in instructions:
        if kind == "EnterPostproc":
            before_postproc = False
        if (
            kind == "Annotate"
            and before_postproc
            and attrs
            and attrs[0] == "meta_schedule.auto_tensorize"
            and len(inputs) > 1
        ):
            value = inputs[1]
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except (ValueError, TypeError):
                    pass
                if value:
                    requested.append(str(value))
        if kind == "Tensorize":
            applied.append(str(attrs[0]))
    clusters = sorted(
        {
            int(x)
            for x in re.findall(
                r"(?:dotp_kernel_1x\d+x\d+|cfu_kernel_\d+x)_(\d+)c", str(instructions)
            )
        }
    )
    return sorted(requested), sorted(applied), clusters


def analyze_tensorization(recs, weights=None):
    """Build JSON-safe record, family, lane and per-target hardware summaries.

    Latencies are seconds. Each record's latency is the mean of its finite,
    positive measurements <1e9 seconds (the existing viewer's failure cutoff).
    Family statistics describe these record means; valid_measurements counts
    individual samples. Unknown applied mappings are never assumed compatible.
    Record indices are zero-based in get_all_tuning_records() order. Workload
    IDs are local to that order; use structural_hash for cross-run joins.
    Global-best membership is relative to the workload and target.
    """
    rows = []
    ids = {}
    workload_metadata = {}
    for index, rec in enumerate(recs):
        if rec.workload not in workload_metadata:
            workload_metadata[rec.workload] = (
                str(rec.workload.as_json()[0]),
                float(estimate_tir_flops(rec.workload.mod)),
            )
        structural_hash, flops = workload_metadata[rec.workload]
        ids.setdefault(structural_hash, len(ids))
        requested, applied, clusters = trace_tensorization(rec.trace)
        identities = [intrinsic_identity(name) for name in applied]
        samples = [
            float(x) for x in (rec.run_secs or []) if math.isfinite(float(x)) and 0 < float(x) < 1e9
        ]
        applied_unknown = any(i["lanes"] is None for i in identities)
        unknown = any(intrinsic_identity(n)["lanes"] is None for n in requested + applied)
        state = (
            "unknown_intrinsic"
            if unknown
            else "tensorized"
            if applied
            else "requested_not_tensorized"
            if requested
            else "no_tensorization_requested"
        )
        rows.append(
            dict(
                workload_id=ids[structural_hash],
                structural_hash=structural_hash,
                target=str(rec.target),
                record_index=index,
                origin_family=None,  # Final traces do not retain generator provenance.
                argument_shapes=(rec.payload[3] or [])
                if isinstance(rec, Record)
                else [a.as_json() for a in rec.args_info or []],
                flops=flops,
                requested_intrinsics=requested,
                applied_intrinsics=applied,
                requested_identities=[intrinsic_identity(n) for n in requested],
                applied_identities=identities,
                channel_tiles=sorted(
                    {
                        intrinsic_identity(n)["channels"]
                        for n in requested + applied
                        if intrinsic_identity(n)["channels"] is not None
                    }
                ),
                rhs_lanes=sorted(
                    {
                        intrinsic_identity(n)["lanes"]
                        for n in requested + applied
                        if intrinsic_identity(n)["lanes"] is not None
                    }
                ),
                clusters=clusters,
                tensorization_status=state,
                status=state if samples else "failed_measurement",
                valid_measurements=len(samples),
                latency_s=statistics.mean(samples) if samples else None,
                required_banks=(
                    max(i["lanes"] for i in identities)
                    if identities and not applied_unknown
                    else None
                    if applied_unknown
                    else 0
                ),
            )
        )
    by_workload = defaultdict(list)
    families = defaultdict(list)
    for row in rows:
        key = (row["structural_hash"], row["target"])
        by_workload[key].append(row)
        family = key + tuple(
            json.dumps(row[k], sort_keys=True)
            for k in (
                "requested_intrinsics",
                "applied_intrinsics",
                "channel_tiles",
                "rhs_lanes",
                "clusters",
                "status",
            )
        )
        families[family].append(row)

    def best(rs):
        return min(
            (r for r in rs if r["latency_s"] is not None),
            key=lambda r: (r["latency_s"], r["record_index"]),
            default=None,
        )

    def latency(r):
        return r["latency_s"] if r else None

    groups = []
    for group in families.values():
        first = group[0]
        values = [r["latency_s"] for r in group if r["latency_s"] is not None]
        winner = best(group)
        global_best = best(by_workload[first["structural_hash"], first["target"]])
        summary = {
            k: first[k]
            for k in (
                "workload_id",
                "structural_hash",
                "target",
                "argument_shapes",
                "flops",
                "requested_intrinsics",
                "applied_intrinsics",
                "channel_tiles",
                "rhs_lanes",
                "clusters",
                "status",
            )
        }
        summary.update(
            records=len(group),
            valid_records=len(values),
            valid_measurements=sum(r["valid_measurements"] for r in group),
            min_s=min(values) if values else None,
            median_s=statistics.median(values) if values else None,
            mean_s=statistics.mean(values) if values else None,
            max_s=max(values) if values else None,
            stddev_s=statistics.pstdev(values) if values else None,
            best_gflops=first["flops"] / winner["latency_s"] / 1e9 if winner else None,
            best_record_index=winner["record_index"] if winner else None,
            contains_global_best=global_best in group if global_best else False,
        )
        groups.append(summary)
    lanes = []
    for (h, target), group in by_workload.items():
        row = dict(
            workload_id=group[0]["workload_id"],
            structural_hash=h,
            target=target,
            flops=group[0]["flops"],
        )
        for width in (1, 2, 4):
            candidates = [r for r in group if r["required_banks"] == width]
            row[f"records_{width}w"] = len(candidates)
            row[f"best_{width}w_s"] = latency(best(candidates))
        row["non_tensorized_records"] = sum(not r["applied_intrinsics"] for r in group)
        row["requested_not_applied_records"] = sum(
            bool(r["requested_intrinsics"]) and not r["applied_intrinsics"] for r in group
        )
        winner = best(group)
        row["best_record_index"] = winner["record_index"] if winner else None
        row["best_mapping"] = (
            winner["applied_intrinsics"] or [winner["tensorization_status"]] if winner else None
        )
        for width in (1, 2):
            a, b = row[f"best_{width}w_s"], row["best_4w_s"]
            row[f"speedup_4w_over_{width}w"] = a / b if a is not None and b is not None else None
        lanes.append(row)
    hardware = []
    for target in sorted({r["target"] for r in rows}):
        for limit in (1, 2, 4):
            selected, missing = [], []
            total = 0.0
            required_hashes = dict.fromkeys(list(ids) + list(weights or {}))
            for h in required_hashes:
                group = by_workload.get((h, target), [])
                if weights is not None and h not in weights:
                    raise ValueError(f"Missing workload weight for {h}")
                weight = float(weights[h]) if weights is not None else 1.0
                if not math.isfinite(weight) or weight < 0:
                    raise ValueError(f"Invalid workload weight for {h}")
                if not math.isfinite(weight) or weight < 0:
                    raise ValueError(f"Invalid workload weight for {h}: {weight}")
                if weight == 0:
                    continue
                winner = best(
                    [
                        r
                        for r in group
                        if r["required_banks"] is not None and r["required_banks"] <= limit
                    ]
                )
                if winner is None:
                    missing.append(h)
                else:
                    total += weight * winner["latency_s"]
                    selected.append(
                        dict(structural_hash=h, record_index=winner["record_index"], weight=weight)
                    )
            hardware.append(
                dict(
                    target=target,
                    max_banks=limit,
                    complete=not missing,
                    latency_s=total if not missing else None,
                    covered_latency_s=total,
                    missing_workloads=missing,
                    selected_records=selected,
                    weighting="weighted"
                    if weights is not None
                    else "unweighted sum of unique workloads",
                )
            )
    return dict(records=rows, families=groups, workloads=lanes, hardware_estimates=hardware)


def export_tensorization(analysis, destination):
    path = Path(destination)
    if path.suffix.lower() == ".json":
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(analysis, indent=2, allow_nan=False) + "\n")
    elif path.suffix.lower() == ".csv":
        # A single CSV with a row type and union schema retains all identities.
        rows = [
            dict(row_type=kind, **r)
            for kind in ("records", "families", "workloads", "hardware_estimates")
            for r in analysis[kind]
        ]
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v)
                        if isinstance(v, (list, dict))
                        else "N/A"
                        if v is None
                        else v
                        for k, v in row.items()
                    }
                )
    else:
        raise ValueError("Export filename must end in .json or .csv")


def print_tensorization_details(analysis, details=False, hardware=False):
    def fmt(value):
        return (
            "N/A" if value is None else f"{value:.10g}" if isinstance(value, float) else str(value)
        )

    if details:
        print("\n## Tensorization Families ##")
        print("Latencies in seconds; statistics over record means; stddev is population stddev.")
        for row in analysis["families"]:
            print(" | ".join(f"{k}={fmt(v)}" for k, v in row.items()))
        print("\n## Lane-width Summary ##")
        print(
            "Mixed mappings counted by maximum required width; complete identities retained in best_mapping and export."
        )
        columns = list(analysis["workloads"][0]) if analysis["workloads"] else []
        print(" | ".join(columns))
        for row in analysis["workloads"]:
            print(" | ".join(fmt(row[k]) for k in columns))
    if hardware:
        print("\n## Hardware-compatible Model Latency Estimates ##")
        print("Database-derived estimates, not measured end-to-end hardware latency.")
        for row in analysis["hardware_estimates"]:
            value = (
                f"{row['latency_s'] * 1000:.6f} ms"
                if row["complete"]
                else "incomplete coverage; missing=" + str(row["missing_workloads"])
            )
            print(f"{row['target']} max {row['max_banks']} banks: {value} ({row['weighting']})")


def summarize_records(
    records,
    *,
    tensorization_details=False,
    hardware_summary=False,
    export=None,
    workload_weights=None,
):
    """Report one row per workload and target from metadata, without replay."""
    ids = {}
    groups = {}
    unique = set()
    times = []
    applied_counts = Counter()
    requested = Counter()
    successful = 0
    for record in records:
        workload = record.workload
        if workload not in ids:
            ids[workload] = (len(ids), str(workload.as_json()[0]))
        if record.key not in groups:
            index, structural_hash = ids[workload]
            groups[record.key] = dict(
                workload_id=index,
                structural_hash=structural_hash,
                target=str(record.target),
                records=0,
                successful=0,
                best_s=None,
            )
        group = groups[record.key]
        group["records"] += 1
        if record.mean is not None:
            successful += 1
            group["successful"] += 1
            if group["best_s"] is None or record.mean < group["best_s"]:
                group["best_s"] = record.mean
        unique.add(record.identity)
        if record.timestamp is not None:
            times.append(record.timestamp)
        annotations, applied, _ = trace_tensorization(record.trace)
        requested.update(annotations)
        applied_counts.update(applied)
    summary = dict(
        records=len(records),
        workloads=len(ids),
        successful=successful,
        failed=len(records) - successful,
        duplicates=len(records) - len(unique),
        timestamps=dict(
            count=len(times), oldest=min(times, default=None), latest=max(times, default=None)
        ),
        groups=list(groups.values()),
        tensor_intrinsics=dict(applied_counts),
        requested_intrinsics=dict(requested),
    )
    if tensorization_details or hardware_summary or export or workload_weights is not None:
        analysis = analyze_tensorization(records, workload_weights)
        if export:
            export_tensorization(analysis, export)
        if tensorization_details:
            summary["tensorization"] = analysis
        elif hardware_summary or workload_weights is not None:
            summary["hardware_estimates"] = analysis["hardware_estimates"]
    return summary


def print_summary(summary):
    """Print a stable compact report. Machine-readable callers use the returned dict."""
    for name, value in summary.items():
        if name == "groups":
            for group in value:
                best = group["best_s"]
                measurement = "unavailable" if best is None else f"{best:.10g} s"
                print(
                    f"Workload {group['workload_id']}  {group['target']}  "
                    f"{group['successful']}/{group['records']} successful  best {measurement}"
                )
        elif name == "details":
            for row in value:
                print(f"Record {row['record']}")
                for key, detail in row.items():
                    if key != "record":
                        print(
                            detail
                            if isinstance(detail, str)
                            else json.dumps(detail, sort_keys=True)
                        )
        elif name == "tensorization":
            print_tensorization_details(value, details=True, hardware=True)
        elif isinstance(value, (dict, list)):
            print(name, json.dumps(value, sort_keys=True))
        else:
            print(name, value)


def view_ms_db(
    in_db,
    allow_empty=False,
    tensorization_details=False,
    hardware_summary=False,
    export=None,
    workload_weights=None,
    *,
    module_equality="structural",
    limit=None,
):
    """View an in-memory or serialized database using the shared report."""
    records = read_records(in_db, module_equality, limit)
    if not allow_empty and not records:
        raise ValueError("Empty MetaSchedule database.")
    if export:
        protect_output(Path(export), [in_db])
    report = summarize_records(
        records,
        tensorization_details=tensorization_details,
        hardware_summary=hardware_summary,
        export=export,
        workload_weights=workload_weights,
    )
    print_summary(report)
    return report


def view_ms_db_wrapper(db_arg, allow_empty=False, **kwargs):
    return view_ms_db(db_arg, allow_empty=allow_empty, **kwargs)


if __name__ == "__main__":
    import sys
    from tvm.driver.flex.main import main

    sys.exit(main(["db", "view", *sys.argv[1:]]))
