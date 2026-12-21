import logging
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from tvm import meta_schedule as ms
from tvm.tir.analysis import estimate_tir_flops

from .db_utils import load_ms_db_wrapper

# from .filter_db import drop_duplicate_candidates_helper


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
    instructions = trace.as_json()[0]
    requested, applied = [], []
    before_postproc = True
    for kind, inputs, attrs, _ in instructions:
        if kind == "EnterPostproc":
            before_postproc = False
        if kind == "Annotate" and before_postproc and attrs[0] == "meta_schedule.auto_tensorize":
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
        {int(x) for x in re.findall(r"(?:dotp_kernel_1x\d+x\d+|cfu_kernel_\d+x)_(\d+)c", str(instructions))}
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
        samples = [float(x) for x in (rec.run_secs or []) if math.isfinite(float(x)) and 0 < float(x) < 1e9]
        applied_unknown = any(i["lanes"] is None for i in identities)
        unknown = any(intrinsic_identity(n)["lanes"] is None for n in requested + applied)
        state = (
            "unknown_intrinsic"
            if unknown
            else "tensorized" if applied else "requested_not_tensorized" if requested else "no_tensorization_requested"
        )
        rows.append(
            dict(
                workload_id=ids[structural_hash],
                structural_hash=structural_hash,
                target=str(rec.target),
                record_index=index,
                origin_family=None,  # Final traces do not retain generator provenance.
                argument_shapes=[a.as_json() for a in rec.args_info],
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
                    else None if applied_unknown else 0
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
            for k in ("requested_intrinsics", "applied_intrinsics", "channel_tiles", "rhs_lanes", "clusters", "status")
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
        row = dict(workload_id=group[0]["workload_id"], structural_hash=h, target=target, flops=group[0]["flops"])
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
        row["best_mapping"] = winner["applied_intrinsics"] or [winner["tensorization_status"]] if winner else None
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
                    raise ValueError(f"Invalid workload weight for {h}: {weight}")
                if weight == 0:
                    continue
                winner = best([r for r in group if r["required_banks"] is not None and r["required_banks"] <= limit])
                if winner is None:
                    missing.append(h)
                else:
                    total += weight * winner["latency_s"]
                    selected.append(dict(structural_hash=h, record_index=winner["record_index"], weight=weight))
            hardware.append(
                dict(
                    target=target,
                    max_banks=limit,
                    complete=not missing,
                    latency_s=total if not missing else None,
                    covered_latency_s=total,
                    missing_workloads=missing,
                    selected_records=selected,
                    weighting="weighted" if weights is not None else "unweighted sum of unique workloads",
                )
            )
    return dict(records=rows, families=groups, workloads=lanes, hardware_estimates=hardware)


def export_tensorization(analysis, destination):
    path = Path(destination)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n")
    elif path.suffix.lower() == ".csv":
        # A single CSV with a row type and union schema retains all identities.
        rows = [
            dict(row_type=kind, **r)
            for kind in ("records", "families", "workloads", "hardware_estimates")
            for r in analysis[kind]
        ]
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v) if isinstance(v, (list, dict)) else "N/A" if v is None else v
                        for k, v in row.items()
                    }
                )
    else:
        raise ValueError("Export filename must end in .json or .csv")


def print_tensorization_details(analysis, details=False, hardware=False):
    def fmt(value):
        return "N/A" if value is None else f"{value:.10g}" if isinstance(value, float) else str(value)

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


def view_ms_db(
    in_db,
    allow_empty: bool = False,
    tensorization_details=False,
    hardware_summary=False,
    export=None,
    workload_weights=None,
):
    # print("DB", in_db, dir(in_db))
    recs = in_db.get_all_tuning_records()
    # print("recs", recs, len(recs))
    hash2recs = defaultdict(list)
    workloads = []
    workload2args = {}
    workload2flops = {}
    workload2hash = {}
    workload2recs = defaultdict(list)
    workload2targets = defaultdict(set)
    workload2secs = defaultdict(list)
    targets = []
    target2recs = defaultdict(list)
    target2workloads = defaultdict(set)
    tensorize_hist = defaultdict(lambda: {"valid": 0, "invalid": 0})
    workload_target2tensorize = defaultdict(lambda: defaultdict(lambda: {"valid": 0, "invalid": 0}))
    # TODO: optionally call drop_duplicate_candidates_helper, drop_duplicate_candidates_helper(lower=True)
    if len(recs) == 0:
        if allow_empty:
            print("Empty DB (no records found)")
            return
        else:
            raise RuntimeError("Empty DB (no records found)")

    for rec in recs:
        # print("rec", rec, dir(rec))
        # print("rec.args_info", rec.args_info)
        rec_json = str(rec.as_json()).encode()
        # print("rec_json", rec_json, type(rec_json))
        import hashlib

        m = hashlib.sha256()
        m.update(rec_json)
        rec_hash = m.hexdigest()
        hash2recs[rec_hash].append(rec)
        args_info = rec.args_info
        # print("rec.as_json()", rec.as_json())
        # print("rec.run_secs", rec.run_secs)
        # print("rec.timestamp", rec.timestamp)
        # input("!")
        target = rec.target
        target_str = str(target)
        # print("target", target, dir(target), type(target))
        workload = rec.workload
        # from tvm import tir
        # sch = tir.Schedule(workload.mod)
        # print("sch", sch, dir(sch))
        # print("sch.mod", sch.mod)
        # rec.trace.apply_to_schedule(
        #     sch,
        #     remove_postproc=False,
        # )
        # print("sch", sch, dir(sch))
        # print("sch.mod", sch.mod)
        # print("workload", workload, dir(workload))
        if workload not in workloads:
            workloads.append(workload)
            workload2args[workload] = args_info
            workload2hash[workload] = workload.as_json()[0]
            flops = estimate_tir_flops(workload.mod)
            workload2flops[workload] = flops
        workload2recs[workload].append(rec)
        if target_str not in targets:
            targets.append(target_str)
        target2recs[target_str].append(rec)
        target2workloads[target_str].add(workload)
        workload2targets[workload].add(target_str)
        workload2secs[workload].extend(rec.run_secs or [])
        _, applied, _ = trace_tensorization(rec.trace)
        for intrin_name in sorted(set(applied)):
            workload_target = (workload, target_str)
            valid_secs = [
                float(secs) for secs in (rec.run_secs or []) if math.isfinite(float(secs)) and 0 < float(secs) < 1e9
            ]
            state = "valid" if valid_secs else "invalid"
            tensorize_hist[intrin_name][state] += 1
            workload_target2tensorize[workload_target][intrin_name][state] += 1
    hash2counts = {k: len(v) for k, v in hash2recs.items()}
    hash2duplicate_counts = {k: cnt - 1 for k, cnt in hash2counts.items() if cnt > 1}
    num_duplicates = sum(hash2duplicate_counts.values())
    # print("workloads", workloads, len(workloads))
    # print("workload_target2tensorize", workload_target2tensorize)
    print("--- MS Database ---")
    print("## Timestamps ##")
    timestamps = [float(rec.timestamp) for rec in recs if rec.timestamp is not None]
    # print("timestamps", timestamps, len(timestamps))
    t_oldest = min(timestamps) if timestamps else 0
    t_latest = max(timestamps) if timestamps else 0

    # TODO: Timestamps per Workload/Target

    t_oldest_str = datetime.utcfromtimestamp(t_oldest).strftime("%Y-%m-%d %H:%M:%S")
    t_latest_str = datetime.utcfromtimestamp(t_latest).strftime("%Y-%m-%d %H:%M:%S")
    print(f"Count: {len(timestamps)}")
    # print(f"Oldest: {t_oldest}, Latest: {t_latest}")
    print(f"Oldest: {t_oldest_str}, Latest: {t_latest_str}")
    print()
    print("## Workloads ##")
    num_workloads = len(workloads)
    print(f"Count: {num_workloads}")
    for workload in workloads:
        # print("workload", workload, dir(workload))
        workload_str = str(workload)
        workload_str = workload_str.replace("meta_schedule.", "")
        # print("workload.mod", workload.mod, dir(workload.mod))
        workload_hash = workload2hash[workload]
        workload_args = workload2args[workload]
        workload_args = str(workload_args).replace("TensorInfo", "")
        workload_args = workload_args.replace('"', "")
        workload_args = workload_args.replace(" ", "")
        workload_flops = workload2flops[workload]
        print(f"- {workload_str} ({workload_hash}) {workload_args}: {int(workload_flops)} FLOP")
        # input("!")
    print()
    print("## Targets ##")
    num_targets = len(targets)
    print(f"Count: {num_targets}")
    for target in targets:
        print(f"- {target}")
    print()
    print("## Records ##")
    num_recs = len(recs)
    print(f"Count: {num_recs}")
    print(f"Duplicates: {num_duplicates}")

    print()
    print("## Records by Workload ##")
    for workload, workload_recs in workload2recs.items():
        workload_str = str(workload)
        workload_str = workload_str.replace("meta_schedule.", "")
        num_workload_recs = len(workload_recs)
        num_workload_targets = len(workload2targets[workload])
        print(f"- {workload_str}: #recs={num_workload_recs} #targets={num_workload_targets}")

    print()
    print("## Measures by Workload ##")
    for workload, workload_secs in workload2secs.items():
        # print("workload_secs", workload_secs)
        workload_str = str(workload)
        workload_str = workload_str.replace("meta_schedule.", "")
        invalid_secs = [secs for secs in workload_secs if not math.isfinite(float(secs)) or secs <= 0 or secs >= 1e9]
        num_invalid = len(invalid_secs)
        num_workload_secs = len(workload_secs)
        num_invalid_rel = num_invalid / num_workload_secs if num_workload_secs else 0
        valid_secs = [float(secs) for secs in workload_secs if math.isfinite(float(secs)) and 0 < secs < 1e9]
        workload_flops = workload2flops[workload]
        valid_flops_per_sec = [workload_flops / secs for secs in valid_secs]
        num_workload_secs = len(workload_secs)
        has_valid = len(valid_secs) > 0
        if has_valid:
            min_secs = min(valid_secs)
            max_secs = max(valid_secs)
            mean_secs = sum(valid_secs) / len(valid_secs)
            min_flops = min(valid_flops_per_sec)
            max_flops = max(valid_flops_per_sec)
            mean_flops = sum(valid_flops_per_sec) / len(valid_flops_per_sec)
            print(
                f"- {workload_str}: #measures={num_workload_secs} #invalid={num_invalid} [{num_invalid_rel*100:.1f}%] min={min_secs:.10g}s [{max_flops/1e9:.10g} GFLOP/s] max={max_secs:.10g}s [{min_flops/1e9:.10g} GFLOP/s] mean={mean_secs:.10g}s [{mean_flops/1e9:.10g} GFLOP/s]"
            )
        else:
            print(
                f"- {workload_str}: #measures={num_workload_secs} #invalid={num_invalid} [{num_invalid_rel*100:.1f}%] min=N/As [N/A GFLOP/s] max=N/As [N/A GFLOP/s] mean=N/As [N/A GFLOP/s]"
            )
        # TODO: GFLOP/s
        # TODO: make secs,... optional via cli

    print()
    print("## Records by Target ##")
    for target, target_recs in target2recs.items():
        num_target_recs = len(target_recs)
        num_target_workloads = len(target2workloads[target])
        print(f"- {target}: #recs={num_target_recs} #workloads={num_target_workloads}")
    print()
    print("## Tensorization ##")
    print(f"Unique Count: {len(tensorize_hist)}")
    total_count = sum(freqs["valid"] + freqs["invalid"] for freqs in tensorize_hist.values())
    print(f"Total Count: {total_count}")
    for intrin, freqs in tensorize_hist.items():
        valid_freq, invalid_freq = freqs["valid"], freqs["invalid"]
        total_freq = valid_freq + invalid_freq
        invalid_freq_rel = invalid_freq / total_freq
        print(f"- {intrin}: #recs={total_freq} #invalid={invalid_freq} [{invalid_freq_rel*100:.1f}%]")
    # workload_target2tensorize
    print()
    print("## Tensorization by Workload & Target ##")
    for (workload, target_str), tensorize_hist_ in workload_target2tensorize.items():
        print(f"({workload}, {target_str}):")
        for intrin, freqs in tensorize_hist_.items():
            valid_freq, invalid_freq = freqs["valid"], freqs["invalid"]
            total_freq = valid_freq + invalid_freq
            invalid_freq_rel = invalid_freq / total_freq
            print(f"  - {intrin}: #recs={total_freq} #invalid={invalid_freq} [{invalid_freq_rel*100:.1f}%]")

    if tensorization_details or hardware_summary or export:
        analysis = analyze_tensorization(recs, weights=workload_weights)
        print_tensorization_details(analysis, tensorization_details, hardware_summary)
        if export:
            export_tensorization(analysis, export)
        return analysis


# def view_ms_db_dir(in_db_dir):
#     in_db_path = Path(in_db_dir)
#     path_workload = in_db_path / "database_workload.json"
#     path_tuning_record = in_db_path / "database_tuning_record.json"
#     in_db = ms.database.JSONDatabase(
#         path_workload=str(path_workload),
#         path_tuning_record=str(path_tuning_record),
#         allow_missing=False,
#     )
#     view_ms_db(in_db)
#
#
# def view_ms_db_file(in_db_file):
#     in_db_path = Path(in_db_file)
#     assert in_db_path.is_file()
#     suffix = in_db_path.suffix
#     assert suffix == ".json"
#     if "workload" in in_db_path.stem:
#         path_workload = in_db_path
#         path_tuning_record = in_db_path.parent / in_db_path.name.replace("workload", "tuning_record")
#     elif "tuning_record" in in_db_path.stem:
#         path_tuning_record = in_db_path
#         path_workload = in_db_path.parent / in_db_path.name.replace("tuning_record", "workload")
#     else:
#         raise ValueError("Invalid MS DB file name: {in_db_path.name}")
#     in_db = ms.database.JSONDatabase(
#         path_workload=str(path_workload),
#         path_tuning_record=str(path_tuning_record),
#         allow_missing=False,
#     )
#     view_ms_db(in_db)
#
#
# def view_ms_db_archive(in_db_archive):
#     in_db_path = Path(in_db_archive)
#     with tempfile.TemporaryDirectory() as tmpdirname:
#         if tarfile.is_tarfile(in_db_path):
#             temp_in_db_path = Path(tmpdirname) / "in_db"
#             with tarfile.open(in_db_path) as f:
#                 f.extractall(path=temp_in_db_path)
#             has_workdir = False
#             if (temp_in_db_path / "work_dir").is_dir():
#                 has_workdir = True
#                 temp_in_db_path = temp_in_db_path / "work_dir"
#             view_ms_db_dir(temp_in_db_path)
#         else:
#             raise ValueError(f"Unsupported format")


def view_ms_db_wrapper(db_arg, allow_empty: bool = False, **kwargs):
    db = load_ms_db_wrapper(db_arg)
    # print("db", db)
    assert isinstance(db, ms.Database)
    _ = view_ms_db(db, allow_empty=allow_empty, **kwargs)
    # if isinstance(db_arg, ms.Database):
    #     _ = view_ms_db(db_arg)
    #     return
    # in_path = Path(db_arg)
    # assert in_path.exists()
    # if in_path.is_dir():
    #     view_ms_db_dir(in_path)
    #     return
    # if in_path.is_file():
    #     if in_path.suffix == ".json":
    #         view_ms_db_file(in_path)
    #     assert in_path.suffix in [".tar"]
    #     view_ms_db_archive(in_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db", type=str, help="input file/dir")
    parser.add_argument("--allow-empty", action="store_true", help="Do not fail if DB is empty")

    parser.add_argument("--tensorization-details", action="store_true")
    parser.add_argument("--hardware-summary", action="store_true")
    parser.add_argument("--export", help="Write record/family/workload statistics to .json or .csv")
    parser.add_argument("--workload-weights", help="JSON object mapping structural hashes to occurrence weights")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    view_ms_db_wrapper(
        args.db,
        allow_empty=args.allow_empty,
        tensorization_details=args.tensorization_details,
        hardware_summary=args.hardware_summary,
        export=args.export,
        workload_weights=json.loads(Path(args.workload_weights).read_text()) if args.workload_weights else None,
    )
