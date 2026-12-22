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

"""Select MetaSchedule results by metadata, measurements and candidate TIR."""

from collections import Counter
import math

import tvm
from tvm import meta_schedule as ms

from .prune_db import top_records
from .records import as_database, publish, read_records


def _names(value):
    items = value.split(",") if isinstance(value, str) else value
    return {str(item).strip() for item in items if str(item).strip()}


def _candidate_records(records, lower):
    """Deduplicate by structural equality, including workload and target in the key."""
    pool = ms.database.MemoryDatabase()
    best = {}
    for record in records:
        mod = record.replay().as_measure_candidate().sch.mod
        if lower:
            mod = tvm.lower(mod)
        key = (record.key, pool.commit_workload(mod))
        prior = best.get(key)
        if (
            prior is None
            or record.mean is not None
            and (prior.mean is None or record.mean < prior.mean)
        ):
            best[key] = record
    keep = set(best.values())
    return [record for record in records if record in keep]


def select_records(
    records,
    filter_topk=None,
    filter_all_topk=None,
    filter_target_str=None,
    filter_target_kind=None,
    filter_target_mcpu=None,
    filter_target_model=None,
    filter_target_tag=None,
    filter_target_device=None,
    filter_target_num_cores=None,
    filter_target_keys=None,
    filter_target_mattr=None,
    filter_timestamp_min=None,
    filter_timestamp_max=None,
    filter_tensor_intrin=None,
    drop_failing=False,
    drop_non_failing=False,
    drop_duplicate_recs=False,
    drop_duplicate_candidates=False,
    drop_duplicate_lowered_candidates=False,
):
    """Apply predicates before ranking. Each discarded row has one reason."""
    for bound in (filter_timestamp_min, filter_timestamp_max):
        if bound is not None and not math.isfinite(bound):
            raise ValueError("Timestamp bounds must be finite.")
    if drop_failing and drop_non_failing:
        raise ValueError("Choose only one failure filter.")
    if filter_topk is not None and filter_all_topk is not None:
        raise ValueError("Choose only one top K filter.")
    if (
        filter_timestamp_min is not None
        and filter_timestamp_max is not None
        and filter_timestamp_min > filter_timestamp_max
    ):
        raise ValueError("Minimum timestamp exceeds maximum timestamp.")
    names = None if filter_tensor_intrin is None else _names(filter_tensor_intrin)
    if names is not None and (not names or names.intersection({"all", "none"}) and len(names) > 1):
        raise ValueError("Select intrinsic names, 'all' or 'none'.")
    attributes = {
        "kind": filter_target_kind,
        "mcpu": filter_target_mcpu,
        "model": filter_target_model,
        "tag": filter_target_tag,
        "device": filter_target_device,
        "num-cores": int(filter_target_num_cores) if filter_target_num_cores is not None else None,
    }
    target_string = str(tvm.target.Target(filter_target_str)) if filter_target_str else None

    def rejection(record):
        if drop_failing and record.mean is None:
            return "failing"
        if drop_non_failing and record.mean is not None:
            return "successful"
        attrs = record.payload[2] or {}
        if target_string is not None and str(record.target) != target_string:
            return "target_str"
        for key, value in attributes.items():
            if value is not None and attrs.get(key) != value:
                return "target_" + key.replace("-", "_")
        for key, value in (("keys", filter_target_keys), ("mattr", filter_target_mattr)):
            if value is not None and _names(value) != set(attrs.get(key, [])):
                return "target_" + key
        if filter_timestamp_min is not None and (
            record.timestamp is None or record.timestamp < filter_timestamp_min
        ):
            return "timestamp_min"
        if filter_timestamp_max is not None and (
            record.timestamp is None or record.timestamp > filter_timestamp_max
        ):
            return "timestamp_max"
        if names is not None:
            used = record.intrinsics
            if (
                names == {"none"}
                and used
                or names == {"all"}
                and not used
                or names not in ({"none"}, {"all"})
                and not names.intersection(used)
            ):
                return "tensor_intrin"
        return None

    selected = []
    reasons = Counter()
    seen = set()
    for record in records:
        reason = rejection(record)
        if reason is None and drop_duplicate_recs:
            key = record.identity
            if key in seen:
                reason = "duplicate_record"
            seen.add(key)
        if reason:
            reasons[reason] += 1
        else:
            selected.append(record)

    for lower, enabled in enumerate((drop_duplicate_candidates, drop_duplicate_lowered_candidates)):
        if enabled:
            previous = len(selected)
            selected = _candidate_records(selected, bool(lower))
            reasons[
                "duplicate_lowered_candidate" if lower else "duplicate_candidate"
            ] += previous - len(selected)
    if filter_topk is not None or filter_all_topk is not None:
        previous = len(selected)
        across = filter_all_topk is not None
        selected = top_records(
            selected, filter_all_topk if across else filter_topk, across_targets=across
        )
        reasons["topk"] += previous - len(selected)
    return selected, dict(+reasons)


def filter_ms_db(in_db, *args, module_equality="structural", **filters):
    """Return a native memory database and the number removed by each filter."""
    records = read_records(in_db, module_equality)
    selected, reasons = select_records(records, *args, **filters)
    return as_database(selected, module_equality), reasons


def filter_ms_db_wrapper(
    in_arg, out_arg, module_equality="structural", limit=None, append=False, *args, **filters
):
    """Filter a local database while preserving serialized traces and metadata."""
    records = read_records(in_arg, module_equality, limit)
    selected, reasons = select_records(records, *args, **filters)
    result = publish(
        selected,
        out_arg,
        inputs=[in_arg],
        count=len(records),
        module_equality=module_equality,
        append=append,
    )
    result["reasons"] = reasons
    return result


if __name__ == "__main__":
    import sys
    from tvm.driver.flex.main import main

    sys.exit(main(["db", "filter", *sys.argv[1:]]))
