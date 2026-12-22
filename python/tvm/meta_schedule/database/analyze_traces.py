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
"""Trace summaries and explicit schedule replay for MetaSchedule databases."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

import tvm
from tvm import tir
from tvm.tir import stmt_functor

from .records import protect_output, read_records
from .view_db import print_summary, summarize_records


def structure_features(structure):
    first_r = structure.index("R")
    return {
        "num_s": structure.count("S"),
        "num_r": structure.count("R"),
        "s_before_first_r": structure[:first_r].count("S"),
        "s_after_first_r": structure[first_r + 1 :].count("S"),
    }


def trace_before_postproc(trace):
    for inst in trace.insts:
        if inst.kind.name == "EnterPostproc":
            break
        yield inst


def detect_write_reuse(trace):
    info = {
        "used": False,
        "cache_write_count": 0,
        "placement": [],
    }

    cache_write_outputs = set()

    for inst in trace_before_postproc(trace):
        kind = inst.kind.name

        if kind == "CacheWrite":
            info["used"] = True
            info["cache_write_count"] += 1

            for out in inst.outputs:
                cache_write_outputs.add(out)

        elif kind in ("ReverseComputeAt", "ComputeAt"):
            if len(inst.inputs) > 0:
                block_rv = inst.inputs[0]

                if block_rv in cache_write_outputs:
                    info["placement"].append(kind)

    return info


def as_int(expr):
    if isinstance(expr, tir.IntImm):
        return int(expr)
    return None


def analyze_final_mod(mod):
    result = {
        "unroll_loops": [],
        "vectorized_loops": [],
        "buffer_loads": [],
        "buffer_stores": [],
        "loops": [],
    }

    for gv, func in mod.functions.items():
        if not isinstance(func, tir.PrimFunc):
            continue

        def visit(node):
            if isinstance(node, tir.For):
                extent = as_int(node.extent)

                loop_info = {
                    "var": node.loop_var.name,
                    "extent": extent,
                    "kind": str(node.kind),
                    "annotations": {str(k): str(v) for k, v in node.annotations.items()},
                }

                result["loops"].append(loop_info)

                # Explicit vectorized loop
                if node.kind == tir.ForKind.VECTORIZED:
                    result["vectorized_loops"].append(loop_info)

                # Unroll-related annotations
                anns = node.annotations

                if "pragma_unroll_explicit" in anns or "pragma_auto_unroll_max_step" in anns:
                    result["unroll_loops"].append(loop_info)

            elif isinstance(node, tir.BufferLoad):
                result["buffer_loads"].append(
                    {
                        "buffer": node.buffer.name,
                        "indices": [str(x) for x in node.indices],
                    }
                )

            elif isinstance(node, tir.BufferStore):
                result["buffer_stores"].append(
                    {
                        "buffer": node.buffer.name,
                        "indices": [str(x) for x in node.indices],
                        "value": str(node.value),
                    }
                )

        stmt_functor.post_order_visit(func.body, visit)

    return result


def get_axis_info(sch, block_name, func_name="main"):
    block_rv = sch.get_block(block_name, func_name=func_name)
    block = sch.get(block_rv)

    result = []

    spatial_idx = 0
    reduction_idx = 0

    for iter_var in block.iter_vars:
        if iter_var.iter_type == tir.IterVar.DataPar:
            result.append(
                {
                    "label": f"S{spatial_idx}",
                    "axis_type": "S",
                }
            )
            spatial_idx += 1

        elif iter_var.iter_type == tir.IterVar.CommReduce:
            result.append(
                {
                    "label": f"R{reduction_idx}",
                    "axis_type": "R",
                }
            )
            reduction_idx += 1

        else:
            result.append(
                {
                    "label": f"U{len(result)}",
                    "axis_type": "U",
                }
            )

    return result


def get_axis_labels(sch, block_name, func_name="main"):
    block_rv = sch.get_block(block_name, func_name=func_name)
    block = sch.get(block_rv)

    labels = []
    spatial_idx = 0
    reduction_idx = 0

    for iter_var in block.iter_vars:
        if iter_var.iter_type == tir.IterVar.DataPar:
            labels.append(f"S{spatial_idx}")
            spatial_idx += 1
        elif iter_var.iter_type == tir.IterVar.CommReduce:
            labels.append(f"R{reduction_idx}")
            reduction_idx += 1
        else:
            labels.append(f"?{len(labels)}")

    return labels


def find_removable_tiling_levels(structure, tiles):
    """
    Find tiling-structure positions that are unit across all axes
    of the corresponding type.

    Example:
        structure = "SSRSRS"
        tiles = [
            {"axis": "S0", "axis_type": "S", "decision": (1, 16, 1, 8)},
            {"axis": "S1", "axis_type": "S", "decision": (4, 2, 16, 1)},
            {"axis": "R0", "axis_type": "R", "decision": (128, 1)},
        ]

    Returns information about removable positions.
    """

    spatial_tiles = [t["decision"] for t in tiles if t["axis_type"] == "S"]
    reduction_tiles = [t["decision"] for t in tiles if t["axis_type"] == "R"]

    num_s_levels = structure.count("S")
    num_r_levels = structure.count("R")

    # Sanity checks
    for decision in spatial_tiles:
        assert len(decision) == num_s_levels, (
            f"Spatial tile {decision} has {len(decision)} factors, "
            f"but structure {structure} has {num_s_levels} S levels"
        )

    for decision in reduction_tiles:
        assert len(decision) == num_r_levels, (
            f"Reduction tile {decision} has {len(decision)} factors, "
            f"but structure {structure} has {num_r_levels} R levels"
        )

    removable = []

    s_idx = 0
    r_idx = 0

    for structure_pos, kind in enumerate(structure):
        if kind == "S":
            factors = [decision[s_idx] for decision in spatial_tiles]

            is_removable = len(factors) > 0 and all(int(x) == 1 for x in factors)

            if is_removable:
                removable.append(
                    {
                        "position": structure_pos,
                        "kind": "S",
                        "level": s_idx,
                        "factors": tuple(int(x) for x in factors),
                    }
                )

            s_idx += 1

        elif kind == "R":
            factors = [decision[r_idx] for decision in reduction_tiles]

            is_removable = len(factors) > 0 and all(int(x) == 1 for x in factors)

            if is_removable:
                removable.append(
                    {
                        "position": structure_pos,
                        "kind": "R",
                        "level": r_idx,
                        "factors": tuple(int(x) for x in factors),
                    }
                )

            r_idx += 1

        else:
            raise ValueError(f"Unsupported tiling structure character: {kind}")

    return removable


def remove_tiling_levels(structure, tiles, removable):
    remove_positions = {x["position"] for x in removable}

    reduced_structure = "".join(c for i, c in enumerate(structure) if i not in remove_positions)

    remove_s_levels = {x["level"] for x in removable if x["kind"] == "S"}
    remove_r_levels = {x["level"] for x in removable if x["kind"] == "R"}

    reduced_tiles = []

    for tile in tiles:
        axis_type = tile["axis_type"]
        decision = tile["decision"]

        if axis_type == "S":
            remove_levels = remove_s_levels
        elif axis_type == "R":
            remove_levels = remove_r_levels
        else:
            reduced_tiles.append(dict(tile))
            continue

        new_decision = tuple(int(x) for i, x in enumerate(decision) if i not in remove_levels)

        new_tile = dict(tile)
        new_tile["decision"] = new_decision
        reduced_tiles.append(new_tile)

    return reduced_structure, reduced_tiles


def detect_rule_usage_from_trace(trace):
    kinds = [inst.kind.name for inst in trace_before_postproc(trace)]
    kind_set = set(kinds)
    # print("kind_set", kind_set)

    return {
        "AddRFactor": {
            "used": "RFactor" in kind_set,
            "matching_insts": [k for k in kinds if k == "RFactor"],
        },
        "AutoInline": {
            "used": bool({"ComputeInline", "ReverseComputeInline"} & kind_set),
            "matching_insts": [k for k in kinds if k in ("ComputeInline", "ReverseComputeInline")],
        },
    }


def get_trace_block_names(trace):
    block_names = []

    for inst in trace.insts:
        if inst.kind.name == "GetBlock":
            # GetBlock attrs are typically:
            #   [block_name, func_name]
            block_name = str(inst.attrs[0])

            if block_name != "root" and block_name not in block_names:
                block_names.append(block_name)

    return block_names


def summarize_traces(
    records, *, replay=False, print_mod=False, print_trace=False, print_info=False, dump_dir=None
):
    """Count serialized instructions. Replay only for verification or TIR inspection."""
    report = summarize_records(records)
    annotations = Counter()
    values = defaultdict(Counter)
    instructions = Counter()
    details = []
    lowered = []
    replayed = 0
    if dump_dir and Path(dump_dir).exists():
        raise ValueError(f"Trace dump already exists at {dump_dir}")
    for idx, record in enumerate(records, 1):
        for kind, inputs, attrs, _ in record.instructions:
            instructions[kind] += 1
            if kind == "Annotate" and attrs:
                name = str(attrs[0])
                annotations[name] += 1
                if len(inputs) > 1:
                    values[name][json.dumps(inputs[1], sort_keys=True)] += 1
        row = {"record": idx}
        if print_trace:
            row["trace"] = record.trace
        if replay or print_mod or print_info or dump_dir:
            native = record.replay()
            replayed += 1
            if print_mod or print_info or dump_dir:
                mod = native.as_measure_candidate().sch.mod
                if print_mod:
                    row["mod"] = mod.script()
                if print_info:
                    row["blocks"] = get_trace_block_names(native.trace)
                    row["rules"] = detect_rule_usage_from_trace(native.trace)
                    row["write_reuse"] = detect_write_reuse(native.trace)
                    row["tir"] = analyze_final_mod(mod)
                if dump_dir:
                    lowered.append(tvm.lower(mod).script())
        if len(row) > 1:
            details.append(row)
    if dump_dir:
        dest = Path(dump_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "dump"
            stage.mkdir()
            (stage / "lowered_mods.json").write_text(
                json.dumps(lowered, indent=2) + "\n", encoding="utf-8"
            )
            stage.rename(dest)
    report.update(
        instructions=dict(instructions),
        annotations=dict(annotations),
        annotation_values={k: dict(v) for k, v in values.items()},
        replayed=replayed,
    )
    if details:
        report["details"] = details
    return report


def analyze_ms_db(
    in_db,
    print_mod=False,
    print_trace=False,
    print_info=False,
    dump_dir=None,
    *,
    module_equality="structural",
    limit=None,
    replay=False,
):
    """Print a trace report and return the original three histogram dictionaries."""
    if dump_dir:
        protect_output(Path(dump_dir), [in_db])
    records = read_records(in_db, module_equality, limit)
    report = summarize_traces(
        records,
        replay=replay,
        print_mod=print_mod,
        print_trace=print_trace,
        print_info=print_info,
        dump_dir=dump_dir,
    )
    print_summary(report)
    return report["annotations"], report["annotation_values"], report["instructions"]


def analyze_ms_db_wrapper(
    db_arg, print_mod=False, print_trace=False, print_info=False, dump_dir=None, **options
):
    return analyze_ms_db(db_arg, print_mod, print_trace, print_info, dump_dir, **options)


if __name__ == "__main__":
    import sys
    from tvm.driver.flex.main import main

    sys.exit(main(["db", "analyze-traces", *sys.argv[1:]]))
