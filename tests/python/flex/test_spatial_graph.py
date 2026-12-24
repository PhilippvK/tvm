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

"""Cross-layer contract. Prices are synthetic microseconds for selection tests only."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms
from tvm.flex import dispatch as d

from compiler_fixtures import extract, fc, get_task, native
from dispatch_fixtures import assessment
from spatial_fixtures import HOST, run


def fork_graph():
    """Equal logical layers on a fan-out, then an unlabelled add and another layer."""
    x = relay.var("data", shape=(1, 4, 3, 4), dtype="float32")
    data = np.arange(48, dtype="float32").reshape(1, 4, 3, 4) - 10
    weight = np.eye(4, dtype="float32").reshape(4, 4, 1, 1)

    def conv(v, scale):
        return relay.nn.conv2d(v, relay.const(weight * scale), channels=4, kernel_size=(1, 1))

    first = conv(x, 1)
    left, right = conv(first, 2), conv(first, 3)
    return tvm.IRModule.from_expr(conv(left + right, 4)), {"data": data}, data * 20


def graph_case():
    mod, feed, ref = fork_graph()
    a = assessment(mod, HOST)
    calls = a.report.occurrences
    assert len({c.workload_id for c in calls if c.id != "call3"}) == 1
    work = a.report.workloads[calls[0].workload_id]

    def impl(x, y):
        return fc.Implementation(layout=d.conv_layout(work, x, "HWOI", y))

    first = impl("NCHW", "NHWC")
    after = impl("NHWC", "NCHW")
    ex = extract(
        mod,
        target=HOST,
        per_call={"call0": (first,), "call1": (after,), "call2": (after,), "call4": (after,)},
    )
    db = ms.database.MemoryDatabase()
    return ex, db, feed, ref


def prices(ex, db, base, changed):
    records = []
    for i in range(len(base)):
        baseline = get_task(ex, "graph.base", i)
        other = get_task(ex, "graph.option1", i)
        records.append(native(db, ex, baseline, base[i]))
        if other != baseline:
            records.append(native(db, ex, other, changed[i]))
    return records


def test_route_counts_shared_views_and_reprices():
    ex, db, feed, ref = graph_case()
    obs = prices(ex, db, [1, 7, 8, 2, 11], [10, 1, 1, 2, 2])
    edge = "call0.0:NCHW->NHWC"
    post = "call3.0:NCHW->NHWC"
    assert edge in ex.edge_tasks and post in ex.edge_tasks
    chosen = fc.select_graph(ex, obs, database=db, conversion_us={edge: 4, post: 3})
    assert chosen.total_us == 14 and len(chosen.calls) == 5
    assert chosen.calls["call0"].variant == "graph.base"
    assert chosen.calls["call2"].variant == "graph.option1"
    assert chosen.charges == {edge: 4, post: 3}
    assert chosen.calls["call1"].spatial.workload == chosen.calls["call0"].spatial.workload
    assert chosen.calls["call1"].spatial.weight != chosen.calls["call2"].spatial.weight
    saved = fc.GraphSelection.from_json(chosen.to_json())
    assert chosen == saved
    built = fc.build(ex, saved, database=db)
    np.testing.assert_array_equal(run(built, feed), ref)
    assert sum(item.call is None for item in built.flex_manifest.invocations) == 2
    with pytest.raises(ValueError, match="stale|reproduce"):
        fc.build(ex, replace(saved, total_us=13), database=db)
    # Omit the specific view cost. A legal combination can avoid it completely.
    no_view = fc.select_graph(ex, obs, database=db, conversion_us={post: 3})
    assert no_view.total_us == 19 and no_view.calls["call0"].variant == "graph.option1"
    assert no_view.charges == {post: 3}
    np.testing.assert_array_equal(run(fc.build(ex, no_view, database=db), feed), ref)


def test_graph_dp_against_enumeration():
    ex, db, _, _ = graph_case()
    rng = np.random.default_rng(19776)
    size = 4 * 3 * 4 * 4
    for _ in range(10):
        base, other = rng.integers(1, 13, size=(2, 5)).tolist()
        obs = prices(ex, db, base, other)
        cost = int(rng.integers(1, 6))
        limit = int(rng.integers(3, 6)) * size
        result = fc.select_graph(ex, obs, database=db, conversion_us=cost, workspace_bytes=limit)
        scores = []
        for a, b, c, e in product((0, 1), repeat=4):
            views = a != b or a != c
            # Peak is at either the second consumer, the residual add or the final output.
            peak = (3 + int(views)) * size
            if peak <= limit:
                total = sum(
                    (other if option else base)[i] for i, option in enumerate((a, b, c, 0, e))
                )
                scores.append(total + cost * (views + e))
        assert result.total_us == min(scores)
        assert result.peak_bytes <= limit
    with pytest.raises(ValueError, match="workspace"):
        fc.select_graph(ex, obs, database=db, conversion_us=cost, workspace_bytes=2 * size)
    with pytest.raises(ValueError, match="unknown"):
        fc.select_graph(ex, obs, database=db, conversion_us={"bad": 1})


def test_graph_missing_or_stale():
    ex, db, _, _ = graph_case()
    obs = prices(ex, db, [2] * 5, [3] * 5)
    with pytest.raises(ValueError, match="call3"):
        fc.select_graph(
            ex, [o for o in obs if o.trial.task != get_task(ex, "graph.base", 3).id], database=db
        )
    chosen = fc.select_graph(ex, obs, database=db)
    with pytest.raises(ValueError, match="stale|reproduce|call"):
        fc.build(ex, chosen, database=ms.database.MemoryDatabase())
    with pytest.raises(ValueError, match="source|unknown"):
        extract(fork_graph()[0], target=HOST, per_call={"typo": (fc.Implementation(),)})
