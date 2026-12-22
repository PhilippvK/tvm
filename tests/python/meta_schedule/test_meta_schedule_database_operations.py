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

"""Selection, ranking, merging and programmatic database compatibility."""

from collections import Counter
import json
import pytest
import tvm
from tvm import meta_schedule as ms, te, tir
from tvm.meta_schedule.database.records import read_records


def db_for(specs):
    db = ms.database.MemoryDatabase()
    for n, kind, latency, stamp in specs:
        x = te.placeholder((n,), name="x")
        y = te.compute((n,), lambda i: x[i] + 1, name="y")
        mod = tvm.IRModule({"main": te.create_prim_func([x, y])})
        sch = tir.Schedule(mod)
        sch.get_block("root")
        sch.enter_postproc()
        db.commit_tuning_record(
            ms.database.TuningRecord(
                sch.trace,
                db.commit_workload(mod),
                [latency] if latency is not None else None,
                tvm.target.Target(kind) if kind else None,
                None,
                stamp,
                n,
            )
        )
    return db


@pytest.fixture
def sample():
    return db_for(
        [
            (4, "llvm -num-cores=2", 0.5, 12.5),
            (4, "llvm -num-cores=2", 0.25, 15.0),
            (4, "llvm -num-cores=2", 0.25, 15.0),
            (4, "c", 0.125, None),
            (8, "c", 0.125, None),
            (8, "c", 1e10, 14.5),
            (8, None, None, None),
        ]
    )


@pytest.mark.parametrize(
    "options,expected",
    [
        ({"filter_topk": 1}, 3),
        ({"filter_target_kind": "llvm", "filter_topk": 1}, 1),
        ({"filter_all_topk": 1}, 2),
        ({"filter_target_num_cores": 2, "filter_target_keys": "cpu"}, 3),
        ({"filter_timestamp_min": 12.5, "filter_timestamp_max": 14.5}, 2),
        ({"filter_tensor_intrin": "none"}, 7),
        ({"filter_tensor_intrin": "all"}, 0),
        ({"drop_duplicate_recs": True}, 6),
        ({"drop_duplicate_candidates": True}, 4),
        ({"drop_duplicate_lowered_candidates": True}, 4),
        ({"drop_failing": True}, 5),
        ({"drop_non_failing": True}, 2),
    ],
)
def test_filter(sample, options, expected):
    from tvm.meta_schedule.database.filter_db import filter_ms_db

    before = [r.as_json() for r in sample.get_all_tuning_records()]
    out, reasons = filter_ms_db(sample, **options)
    assert len(out) == expected and sum(reasons.values()) == len(sample) - expected
    assert [r.as_json() for r in sample.get_all_tuning_records()] == before
    if options.get("filter_target_kind"):
        assert [r.mean for r in read_records(out)] == [0.25]


@pytest.mark.parametrize(
    "options",
    [
        {"filter_topk": 0},
        {"filter_topk": 1, "filter_all_topk": 2},
        {"drop_failing": True, "drop_non_failing": True},
        {"filter_timestamp_min": 4, "filter_timestamp_max": 2},
    ],
)
def test_bad_options(sample, options):
    from tvm.meta_schedule.database.filter_db import filter_ms_db

    with pytest.raises(ValueError):
        filter_ms_db(sample, **options)


def test_prune_native(sample):
    from tvm.meta_schedule.database.prune_db import prune_ms_db

    dest = ms.database.MemoryDatabase()
    assert prune_ms_db(sample, dest).same_as(dest)
    assert sorted(record.mean for record in read_records(dest)) == [0.125, 0.125, 0.25]
    with pytest.raises(ValueError, match="append"):
        prune_ms_db(sample, dest)
    prune_ms_db(sample, dest, append=True)
    assert len(dest) == 6
    assert len(prune_ms_db(ms.database.MemoryDatabase())) == 0


def test_ordered_merge_and_limit(tmp_path):
    from tvm.meta_schedule.database.merge_dbs import merge_ms_dbs_wrapper

    a = db_for([(4, "llvm", 0.5, 0.5), (8, "llvm", 1e10, 0.5)])
    b = db_for([(4, "llvm", 0.1, 0.5), (8, "llvm", 0.2, 0.5), (4, "c", 0.3, 0.5)])
    for name, options, expected in [
        ("ordered", {"ordered": True}, [0.2, 0.3, 0.5]),
        ("limited", {"limit": 1}, [0.1, 0.5]),
        ("regular", {}, [0.1, 0.2, 0.3, 0.5, None]),
    ]:
        out = tmp_path / name
        result = merge_ms_dbs_wrapper([a, b], out, **options)
        assert Counter(rec.mean for rec in read_records(out)) == Counter(expected)
        assert len(expected) == result["written"]


def test_tensorize_names_do_not_mutate_source(sample):
    from tvm.meta_schedule.database.filter_db import select_records

    records = read_records(sample)
    inst = ["Tensorize", ["b0"], ["stage3_fake", 1], []]
    records[0].instructions.extend([inst, inst])
    before = json.dumps(records[0].trace)
    selected, _ = select_records(records, filter_tensor_intrin="other,stage3_fake")
    assert selected == records[:1]
    assert json.dumps(records[0].trace) == before
