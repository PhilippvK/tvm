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

"""Preserve source assignments across equal workloads and explicit conversion boundaries."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex import dispatch as d

from dispatch_fixtures import (
    FLOAT,
    assessment,
    candidate,
    conv_graph,
    find,
    layout_case,
    region,
    snapshot,
    task,
    trial,
)


def test_same_tir_keys_opposite_graphs():
    a, st, trials = layout_case(equal=True)
    first, second = a.report.occurrences
    assert first.workload_id == second.workload_id
    assert first.weight.constant_id != second.weight.constant_id
    assert len(st.tasks) == len(trials) == 2
    observed = []
    for name in ("XY", "YX"):
        v = find(st.variants, name)
        single = replace(st, variants=(v,))
        result = d.select(a, single, trials)
        assert result.estimate.total_us == 11
        copy = d.Result.from_json(result.to_json())
        steps = [copy.tasks_for(c.id)[0] for c in (first, second)]
        observed.append(sorted(t.tir for t in steps))
        assert "".join(t.id for t in steps) == name
        assert steps[0].layout.data != steps[1].layout.data
    assert observed[0] == observed[1]
    result = d.select(a, st, trials)
    assert result.regions[0].winner == "XY" and "id" in result.regions[0].reason
    with pytest.raises(ValueError, match="source"):
        d.select(assessment(conv_graph(equal=True, change=1)), st, trials)


@pytest.mark.parametrize(
    "price,costs,winner",
    [
        (2, {"XX": 9, "XY": 14, "YX": 10, "YY": 11}, "XX"),
        (0.5, {"XX": 9, "XY": 11, "YX": 7, "YY": 8}, "YX"),
    ],
)
def test_numerical_layout_example(price, costs, winner):
    a, study, trials = layout_case(price)
    result = d.select(a, study, trials)
    (decision,) = result.regions
    assert {row.id: row.cost_us for row in decision.candidates} == costs
    assert decision.winner == winner and result.estimate.total_us == costs[winner]
    assert "conversion" in d.format_summary(result)


def test_random_layout_costs_against_reference():
    a, st, trials = layout_case()
    rng = np.random.default_rng(535)
    for _ in range(32):
        costs = {t.id: int(rng.integers(1, 16)) for t in st.tasks}
        observed = [replace(t, samples=(costs[t.task],)) for t in trials]
        p = int(rng.integers(1, 8))
        choices = [replace(v, charges=[replace(e, us=p) for e in v.charges]) for v in st.variants]
        result = d.select(a, replace(st, variants=choices), observed)
        expected = min(
            (costs["A" + x] + costs["B" + y] + p * ((x != "X") + (x != y) + (y != "X")), x + y)
            for x, y in product("XY", repeat=2)
        )
        assert (result.estimate.total_us, result.regions[0].winner) == expected


def test_fanout_and_required_transitions():
    a, st, trials = layout_case(branch=True)
    (r,) = st.regions
    (v,) = st.variants
    edges = d.conversions(a, r, v, st.tasks)
    assert len(edges) == 3
    assert sum(e.edge.source == "call0" for e in edges) == 1
    assert d.select(a, st, trials).estimate.total_us == 19

    def check(charges):
        return d.select(a, replace(st, variants=(replace(v, charges=charges),)), trials)

    rest = v.charges[1:]
    assert check((replace(v.charges[0], us=None, included=True), *rest)).estimate.total_us == 17
    no_cost = check((replace(v.charges[0], us=None), *rest))
    assert no_cost.estimate.total_us is None
    assert no_cost.regions[0].candidates[0].status == "unmeasured"
    for wrong in (rest, (*v.charges, d.Charge("spurious", "conversion", 1))):
        result = check(wrong)
        assert result.estimate.total_us is None
        row = result.regions[0].candidates[0]
        assert row.status == "ineligible" and "conversion" in str(row.reasons)


def convolution(groups, shape, kernel_size=1, quantized=False):
    channels = 8
    dt = "int8" if quantized else "float32"
    x = relay.var("x", shape=(1, 4, 5, 6), dtype=dt)
    w = relay.const(np.ones((*shape, kernel_size, kernel_size), dt))
    attrs = dict(
        groups=groups,
        kernel_size=(kernel_size, kernel_size),
        channels=channels,
        data_layout="NCHW",
        kernel_layout="OIHW",
    )
    if quantized:
        zero = relay.const(0, "int32")
        scales = relay.const(np.linspace(0.25, 1.0, channels, dtype="float32"))
        expr = relay.qnn.op.conv2d(
            x,
            w,
            zero,
            relay.const(np.arange(channels, dtype="int32")),
            relay.const(0.5, "float32"),
            scales,
            **attrs,
        )
    else:
        expr = relay.nn.conv2d(x, w, **attrs)
    a = assessment(tvm.IRModule.from_expr(expr))
    return a, a.report.workloads[a.report.occurrences[0].workload_id]


@pytest.mark.parametrize(
    "groups,shape,connectivity,encoding",
    [
        (1, (8, 4), "ordinary", "flat"),
        (2, (8, 2), "grouped", "flat"),
        (4, (8, 1), "depthwise", "flat"),
        (4, (4, 2), "depthwise", "split"),
    ],
)
@pytest.mark.parametrize("kernel", [1, 3])
def test_geometry_independent_of_connectivity(groups, shape, connectivity, encoding, kernel):
    _, work = convolution(groups, shape, kernel)
    facts = d.conv_geometry(work)
    assert facts.connectivity == connectivity
    assert facts.pointwise == (kernel == 1)
    assert facts.encoding == encoding
    assert facts.multiplier == (2 if groups == 4 else None)
    with pytest.raises(ValueError, match="layout"):
        d.conv_layout(work, "NCHW4c", "OIHW")


@pytest.mark.parametrize(
    "groups,shape,layout,axis",
    [
        (1, (8, 4), "HWIO", (3,)),
        (2, (8, 2), "HWIO", (3,)),
        (4, (8, 1), "HWIO", (3,)),
        (4, (4, 2), "HWOI", (2, 3)),
        (4, (4, 2), "HWIO", (3, 2)),
    ],
)
def test_per_channel_axes_are_physical(groups, shape, layout, axis):
    a, work = convolution(groups, shape, quantized=True)
    r = region(a, "conv", "call0")
    spec = d.conv_layout(work, "NHWC", layout)
    assert spec.axes == {"weight": axis}
    t = task(a, "impl", "call0", compute="qnn.conv2d", layout=spec, packing="permute")
    v = candidate(r, t)
    transitions = d.conversions(a, r, v, (t,))
    v = replace(v, charges=tuple(d.Charge(e.id, "conversion", 1) for e in transitions))
    for variant, issue in (
        (spec, None),
        (replace(spec, axes={"weight": (0,)}), "qnn_axis"),
        (replace(spec, encoding="other"), "encoding"),
    ):
        item = replace(t, layout=variant)
        study = d.Study(snapshot(a), (r,), (item,), (v,))
        result = d.select(a, study, [trial(study, item, 5)])
        if issue is None:
            assert result.estimate.total_us == 7
        else:
            assert result.estimate.total_us is None
            assert issue in str(result.regions[0].candidates[0].reasons)


def test_cross_region_fanout_requires_an_unconditional_shared_conversion():
    x = relay.var("x", shape=(1, 4, 2, 3))

    def conv(value):
        return relay.nn.conv2d(
            x,
            relay.const(np.full((4, 4, 1, 1), value, dtype="float32")),
            channels=4,
            kernel_size=(1, 1),
        )

    a = assessment(tvm.IRModule.from_expr(relay.Tuple([conv(1), conv(2)])))
    regions, tasks, variants = [], [], []
    for c in a.report.occurrences:
        r = region(a, c.id, c.id, numerical=FLOAT)
        layout = d.conv_layout(a.report.workloads[c.workload_id], "NHWC", "HWIO")
        t = task(
            a, c.id, c.id, compute="conv2d", layout=layout, numerical=FLOAT, packing="transpose"
        )
        v = candidate(r, t)
        edges = d.conversions(a, r, v, (t,))
        regions.append(r)
        tasks.append(t)
        variants.append(replace(v, charges=tuple(d.Charge(e.id, "conversion", 2) for e in edges)))

    with pytest.raises(ValueError, match="across regions"):
        d.Study(snapshot(a), regions, tasks, variants)
    shared = next(e for e in variants[0].charges if e.id.startswith("arg0."))
    local = [replace(v, charges=tuple(e for e in v.charges if e != shared)) for v in variants]
    st = d.Study(snapshot(a), regions, tasks, local, shared=(shared,))
    trials = [trial(st, t, 3) for t in tasks]
    # Two local output conversions, one common input view and two executions.
    assert d.select(a, st, trials).estimate.total_us == 12
    unknown = d.select(a, replace(st, shared=(replace(shared, us=None),)), trials)
    assert unknown.estimate.total_us is None and unknown.estimate.known_us == 10
    assert unknown.estimate.unresolved == ("edge:" + shared.id,)
    more = [replace(t, id=t.id + ".plain", layout=None, packing=None) for t in tasks]
    optional = [candidate(r, t) for r, t in zip(regions, more)]
    conditional = replace(st, tasks=tasks + more, variants=local + optional)
    with pytest.raises(ValueError, match="unconditional"):
        d.select(a, conditional, trials)
    with pytest.raises(ValueError, match="unconditional"):
        d.select(a, replace(st, shared=(replace(shared, id="bogus"),)), trials)
