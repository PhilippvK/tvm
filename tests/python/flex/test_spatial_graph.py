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


def test_independent_replay_keeps_packed_kernel_and_original_source():
    from dispatch_fixtures import FLOAT, conv_graph

    def design(mod):
        original = assessment(mod)
        work = original.report.workloads[original.report.occurrences[0].workload_id]
        kernel = fc.Implementation(kernel="f32_dot4", layout=d.conv_layout(work, "NHWC", "HWIO"))
        return extract(mod, numerical=FLOAT, per_call={"call0": (kernel,)})

    ex = design(conv_graph())
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "graph.option1")
    rows = [
        native(db, ex, get_task(ex, "graph.base"), 10),
        native(db, ex, get_task(ex, "graph.base", 1), 2),
        native(db, ex, task, 1, trace=fc.kernel_trace(ex, task.id)),
    ]
    plan = fc.select_graph(ex, rows, database=db, conversion_us=1)
    assert plan.total_us == 5
    info = plan.calls["call0"].spatial
    assert info.algorithm == "kernel" and info.kernel.id == "f32_dot4"
    assert info.kernel == task.kernel and info.packed_shape and info.weight
    assert plan.calls["call1"].spatial.algorithm == "direct"
    factory = fc.build(ex, fc.GraphSelection.from_json(plan.to_json()), database=db)
    assert sum(inv.call is None for inv in factory.flex_manifest.invocations) == 2
    data = np.arange(24, dtype="float32").reshape(1, 4, 2, 3) - 7
    expected = data
    for channels, offset in ((4, 0), (8, 2)):
        weights = (
            ((np.arange(4 * channels) + offset) % 5 - 2).astype("float32").reshape(channels, 4)
        )
        expected = np.einsum("nchw,oc->nohw", expected, weights)
    np.testing.assert_array_equal(run(factory, {"data": data}), expected)
    with pytest.raises(ValueError, match="stale|reproduce|source"):
        fc.build(design(conv_graph(change=1)), plan, database=db)


def test_workspace_can_prefer_a_smaller_schedule_for_the_same_task():
    ex, db, feed, ref = graph_case()
    tasks = [get_task(ex, "graph.base", i) for i in range(5)]
    obs = [native(db, ex, task, 2) for task in tasks]
    sch = tvm.tir.Schedule(ex.tasks[tasks[2].id].dispatched[0])
    sch.cache_write(sch.get_block("flex_pointwise_conv2d"), 0, "local")
    sch.enter_postproc()
    obs.append(native(db, ex, tasks[2], 1, trace=sch.trace))
    size = ref.nbytes
    normal = fc.select_graph(ex, obs, database=db)
    assert normal.total_us == 9 and normal.peak_bytes == 4 * size
    assert normal.calls["call2"].temporary_bytes == size
    tight = fc.select_graph(ex, obs, database=db, workspace_bytes=3 * size)
    assert tight.peak_bytes == 3 * size and tight.total_us == 10
    assert tight.calls["call2"].task == normal.calls["call2"].task
    assert tight.calls["call2"].record != normal.calls["call2"].record
    assert len(tight.plan.result.trials) == len(obs)
    for selected in (tight, normal):
        np.testing.assert_array_equal(run(fc.build(ex, selected, database=db), feed), ref)


def test_incompatible_layout_without_a_measured_conversion():
    """Neither an unpriced layout change nor charging both consumers is legal."""
    ex, db, feed, expected = graph_case()
    choices = ("graph.base", "graph.option1", "graph.option1", "graph.base", "graph.base")
    obs = [native(db, ex, get_task(ex, variant, i), 1) for i, variant in enumerate(choices)]
    with pytest.raises(ValueError, match="call1.*unpriced view"):
        fc.select_graph(ex, obs, database=db)
    conversion = {"call0.0:NCHW->NHWC": 4}
    chosen = fc.select_graph(ex, obs, database=db, conversion_us=conversion)
    assert chosen.total_us == 9
    assert chosen.charges == conversion
    np.testing.assert_array_equal(run(fc.build(ex, chosen, database=db), feed), expected)
