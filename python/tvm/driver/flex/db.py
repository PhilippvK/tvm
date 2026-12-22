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

"""Argument parsing and dispatch for the local MetaSchedule database commands."""

import argparse
import json
from pathlib import Path
import sys
import tarfile

from tvm.error import TVMError


_COMMANDS = {
    "view": "summarize workloads, targets, measurements and tensorization",
    "filter": "select records by target, time, intrinsic or measurement",
    "merge": "combine databases in input order",
    "prune": "keep the fastest successful record per workload and target",
    "analyze-traces": "inspect instructions and optionally replay schedules",
}


def _positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _filters(parser):
    rank = parser.add_mutually_exclusive_group()
    rank.add_argument(
        "--top-k",
        "--filter-topk",
        dest="filter_topk",
        metavar="K",
        type=_positive,
        help="keep the fastest K successful records per workload and target",
    )
    rank.add_argument(
        "--all-top-k",
        "--filter-all-topk",
        dest="filter_all_topk",
        metavar="K",
        type=_positive,
        help="rank each workload across targets, keeping K successful records",
    )
    for option in ("str", "kind", "mcpu", "model", "tag", "device", "num-cores", "keys", "mattr"):
        parser.add_argument(
            "--target-" + option,
            "--filter-target-" + option,
            dest="filter_target_" + option.replace("-", "_"),
            type=_positive if option == "num-cores" else str,
            metavar="VALUE",
            help="match target "
            + option
            + (" as a comma-separated set" if option in ("keys", "mattr") else ""),
        )
    for name in ("min", "max"):
        parser.add_argument(
            "--timestamp-" + name,
            "--filter-timestamp-" + name,
            dest="filter_timestamp_" + name,
            metavar="SECONDS",
            type=float,
            help="inclusive timestamp " + name,
        )
    parser.add_argument(
        "--tensor-intrin",
        "--filter-tensor-intrin",
        dest="filter_tensor_intrin",
        nargs="?",
        const="all",
        metavar="NAMES",
        help="comma-separated names, all for any Tensorize, or none",
    )
    state = parser.add_mutually_exclusive_group()
    state.add_argument(
        "--drop-failing", action="store_true", help="exclude failed, unmeasured and empty traces"
    )
    state.add_argument(
        "--drop-non-failing",
        action="store_true",
        help="select only failed, unmeasured and empty traces",
    )
    parser.add_argument(
        "--drop-duplicates",
        "--drop-duplicate-recs",
        dest="drop_duplicate_recs",
        action="store_true",
        help="drop exact duplicate workload and record pairs",
    )
    parser.add_argument(
        "--drop-duplicate-candidates",
        action="store_true",
        help="replay and compare scheduled TIR within each workload and target",
    )
    parser.add_argument(
        "--drop-duplicate-lowered-candidates",
        action="store_true",
        help="replay and compare lowered TIR within each workload and target",
    )


def _parser(argv):
    parser = argparse.ArgumentParser(
        prog="flex db",
        description="Inspect and transform local MetaSchedule databases.",
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for name, description in _COMMANDS.items():
        cmd = commands.add_parser(
            name, help=description, description=description.capitalize() + ".", allow_abbrev=False
        )
        if argv[:1] != [name]:
            continue
        cmd.add_argument(
            "source",
            metavar="INPUT",
            nargs="+" if name == "merge" else None,
            help="a directory, either JSON table or a local tar archive",
        )
        cmd.add_argument(
            "--module-equality",
            choices=["structural", "ignore-ndarray", "anchor-block"],
            default="structural",
            help="workload comparison mode (default structural)",
        )
        cmd.add_argument(
            "--limit",
            type=int,
            default=None,
            help="read the first N records per input, zero for all",
        )
        cmd.add_argument(
            "--json", dest="as_json", action="store_true", help="print machine-readable JSON"
        )
        if name in ("filter", "merge", "prune"):
            cmd.add_argument(
                "-o",
                "--output",
                required=True,
                help="new directory, *_workload.json, .tar or .tar.xz",
            )
            cmd.add_argument(
                "--append",
                action="store_true",
                help="append to a compatible directory or JSON pair",
            )
        if name == "filter":
            _filters(cmd)
        elif name == "merge":
            cmd.add_argument(
                "--ordered",
                action="store_true",
                help="prefer the first input with a success for each workload and target",
            )
        elif name == "view":
            cmd.add_argument(
                "--allow-empty",
                dest="allow_empty",
                default=True,
                action="store_true",
                help=argparse.SUPPRESS,
            )
            cmd.add_argument(
                "--require-records",
                dest="allow_empty",
                action="store_false",
                help="reject valid empty databases",
            )
            cmd.add_argument(
                "--tensorization-details",
                action="store_true",
                help="include per-record and family statistics",
            )
            cmd.add_argument(
                "--hardware-summary",
                action="store_true",
                help="include legacy bank compatibility estimates",
            )
            cmd.add_argument(
                "--export",
                type=Path,
                help="write detailed tensorization statistics to a new .json or .csv file",
            )
            cmd.add_argument(
                "--workload-weights",
                type=Path,
                help="JSON file mapping workload hashes to occurrence counts",
            )
        elif name == "analyze-traces":
            cmd.add_argument(
                "--replay", action="store_true", help="verify each trace against its workload"
            )
            cmd.add_argument(
                "--print-trace",
                action="store_true",
                help="include the recorded trace instructions and decisions",
            )
            cmd.add_argument(
                "--print-mod", action="store_true", help="replay and include scheduled TIR"
            )
            cmd.add_argument(
                "--print-info",
                action="store_true",
                help="replay and include block, rule and loop details",
            )
            cmd.add_argument(
                "--dump",
                "--dump-dir",
                dest="dump_dir",
                type=Path,
                help="replay and write lowered_mods.json in a new directory",
            )
    return parser


def _report(action, source, module_equality, limit, **options):
    from tvm.meta_schedule.database.records import protect_output, read_records

    records = read_records(source, module_equality, limit)
    if action == "view":
        from tvm.meta_schedule.database.view_db import summarize_records

        if not options.pop("allow_empty") and not records:
            raise ValueError(f"Empty database at {source}")
        if options["export"]:
            protect_output(options["export"], [source])
        weight_file = options["workload_weights"]
        if weight_file:
            weights = json.loads(weight_file.read_text(encoding="utf-8"))
            if not isinstance(weights, dict):
                raise ValueError("Expected a JSON object with workload weights.")
            options["workload_weights"] = weights
        return summarize_records(records, **options)

    from tvm.meta_schedule.database.analyze_traces import summarize_traces

    if options["dump_dir"]:
        protect_output(options["dump_dir"], [source])
    return summarize_traces(records, **options)


def _execute(action, source, **options):
    sources = source if action == "merge" else [source]
    if any(item.startswith("s3://") for item in sources):
        raise ValueError("flex db accepts local inputs only.")
    if action in ("view", "analyze-traces"):
        return _report(action, source, **options)
    if action == "filter":
        from tvm.meta_schedule.database.filter_db import filter_ms_db_wrapper as operation
    elif action == "prune":
        from tvm.meta_schedule.database.prune_db import prune_ms_db_wrapper as operation
    else:
        from tvm.meta_schedule.database.merge_dbs import merge_ms_dbs_wrapper as operation
    return operation(source, options.pop("output"), **options)


def main(argv, config="default"):
    """Build only the requested parser. Keep command help independent of TVMC."""
    parser = _parser(argv)
    args = vars(parser.parse_args(argv))
    if config != "default":
        parser.error("--config applies to TVMC model commands. Use database flags with flex db.")
    as_json = args.pop("as_json")
    try:
        result = _execute(**args)
        if as_json:
            print(json.dumps(result, sort_keys=True, allow_nan=False))
        elif "written" in result:
            print(
                "  ".join(
                    f"{key} {result[key]}" for key in ("input", "retained", "rejected", "written")
                )
            )
            for reason, count in sorted(result.get("reasons", {}).items()):
                print(f"  {reason} {count}")
        else:
            from tvm.meta_schedule.database.view_db import print_summary

            print_summary(result)
    except (ValueError, TypeError, OSError, EOFError, tarfile.TarError, TVMError) as err:
        print(f"flex db {args['action']} error. {err}", file=sys.stderr)
        return 4
    return 0
