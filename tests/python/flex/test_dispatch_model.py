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

"""Identity, immutability and fixed boundaries for offline alternative selection."""

from dataclasses import replace
import json

import pytest
import tvm
from tvm.flex import dispatch as d

from dispatch_fixtures import (
    EXACT,
    PROOF,
    assessment,
    changed,
    dense_case,
    dense_graph,
    region,
    snapshot,
    task,
)


def test_handover_calls_and_identity():
    a = assessment(dense_graph(handover=True))
    original = a.to_json()
    shapes = [
        (c.id, w.gemm.m, w.gemm.n, w.gemm.k)
        for c in a.report.occurrences
        if (w := a.report.workloads[c.workload_id]).op == "dense"
    ]
    assert shapes == [("call0", 3, 4, 8), ("call1", 3, 3, 8), ("call3", 3, 4, 7)]
    r = region(a, "first", "call0")
    assert r.interface.numerical == EXACT
    assert [port.edge.source for port in r.interface.inputs] == [
        "arg0",
        a.report.occurrences[0].weight.constant_id,
    ]
    assert r.interface.outputs[0].edge.source == "call0"
    assert r.interface.outputs[0].tensor.shape == (3, 4)
    t = task(a, "dot", "call0", kernel_id="i8_dot4")
    assert t.kernel.digest == a.resolution.profile.catalog.get("i8_dot4").digest
    assert t.kernel.provider
    assert t.execution.resolution_digest == a.resolution.digest
    assert snapshot(a).source != snapshot(assessment()).source
    assert snapshot(a).catalog == a.resolution.profile.catalog.digest
    assert snapshot(a).target == a.resolution.digest
    assert a.to_json() == original


def test_constant_identity_and_explicit_reuse():
    a = assessment()
    one, two, dynamic = a.report.occurrences
    assert len({c.workload_id for c in (one, two, dynamic)}) == 1
    assert one.weight.constant_id != two.weight.constant_id and dynamic.weight is None
    assert a.report.outputs.count(a.report.outputs[0]) == 2
    exact = [task(a, "base", c.id) for c in (one, two, dynamic)]
    assert len({t.digest for t in exact}) == 3
    bound = [task(a, "base", c.id, reuse_proof=PROOF) for c in (one, two, dynamic)]
    assert bound[0].digest == bound[1].digest != bound[2].digest
    assert replace(bound[0], id="alias").digest == bound[0].digest
    for changes in (
        dict(abi="direct"),
        dict(schedule="tiled"),
        dict(space="alternate"),
        dict(use_meta_schedule=True),
        dict(disable_qnn_legalize=True),
        dict(canonicalize=False),
        dict(options={"unroll": 3}),
        dict(numerical="other"),
    ):
        assert replace(bound[0], **changes).digest != bound[0].digest


def test_schema_and_round_trip():
    a, study, trials = dense_case()
    for x in (study, trials[0]):
        assert type(x).from_json(x.to_json()) == x
        data = x.to_dict()
        for bad in (
            {**data, "unknown": 1},
            {**data, "version": 42},
            {k: v for k, v in data.items() if k != "version"},
        ):
            with pytest.raises(ValueError):
                type(x).from_json(json.dumps(bad))
        with pytest.raises(ValueError, match="duplicate"):
            type(x).from_json('{"version":1,"version":1}')
    data = study.to_dict()
    data["regions"][0]["calls"][0] = "bogus"
    assert study.regions[0].calls == ("call0",)
    with pytest.raises(TypeError):
        study.tasks[0].options["mutation"] = True
    with pytest.raises(ValueError, match="compiler"):
        replace(study.snapshot, compiler=" ")
    with pytest.raises(ValueError, match="task_digest"):
        replace(trials[0], task_digest="")
    with pytest.raises(ValueError, match="numerical"):
        region(a, "A", "call0", numerical="")
    with pytest.raises(ValueError, match="interface"):
        replace(study.variants[0], interface=None)
    with pytest.raises(ValueError, match="reuse_proof"):
        task(a, "bad", "call0", reuse_proof="")


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_multiplicities(value):
    with pytest.raises(ValueError, match="count"):
        d.Step("abc", ("call0",), count=value)
    with pytest.raises(ValueError, match="executions"):
        region(assessment(), "A", "call0", executions=value)


def test_invalid_structure():
    a, study, _ = dense_case()
    for field in ("regions", "tasks", "variants"):
        items = getattr(study, field)
        with pytest.raises(ValueError, match="duplicate"):
            replace(study, **{field: items + (items[0],)})
    with pytest.raises(ValueError, match="overlap"):
        replace(study, regions=study.regions + (region(a, "AB", "call0", "call1"),))
    with pytest.raises(ValueError, match="duplicate"):
        replace(study, variants=study.variants + (replace(study.variants[0], id="alias"),))
    with pytest.raises(ValueError, match="duplicate"):
        replace(study, tasks=study.tasks + (replace(study.tasks[0], id="alias"),))
    with pytest.raises(ValueError, match="unknown"):
        region(a, "bad", "call9")
    with pytest.raises(ValueError, match="task"):
        replace(
            study,
            variants=changed(study.variants, "A.packed", steps=(d.Step("missing", ("call0",)),)),
        )
    with pytest.raises(ValueError, match="cover"):
        replace(
            study,
            variants=changed(study.variants, "A.packed", steps=(d.Step("packed", ("call1",)),)),
        )
    with pytest.raises(ValueError, match="fallback"):
        replace(study, regions=changed(study.regions, "C", fallback="A.default"))
    with pytest.raises(ValueError, match="uncovered"):
        partial = d.Study(
            study.snapshot,
            study.regions[:1],
            study.tasks,
            tuple(v for v in study.variants if v.region == "A"),
        )
        partial.validate(a)
    with pytest.raises(ValueError, match="source"):
        study.validate(assessment(dense_graph(handover=True)))
    with pytest.raises(ValueError, match="target"):
        study.validate(assessment(target="llvm -device=flex_cpu -profile=host_scalar"))


def test_fixed_boundaries_and_topology():
    a, study, _ = dense_case()
    r = study.regions[0]
    with pytest.raises(ValueError, match="boundary"):
        replace(
            study, regions=changed(study.regions, r.id, interface=study.regions[1].interface)
        ).validate(a)
    from tvm import relay

    x = relay.var("x", shape=(1, 3))
    first = relay.nn.relu(x)
    second = relay.negative(first)
    a = assessment(tvm.IRModule.from_expr(relay.nn.relu(second)))
    cycle = (region(a, "outside", "call0", "call2"), region(a, "inside", "call1"))
    with pytest.raises(ValueError, match="cycle"):
        d.Study(snapshot(a), cycle, (), ()).validate(a)
    whole = region(a, "whole", "call0", "call1", "call2")
    left = task(a, "left", "call0")
    right = task(a, "right", "call1", "call2")
    reversed_steps = (d.Step("right", ("call1", "call2")), d.Step("left", ("call0",)))
    v = d.Variant("reverse", whole.id, whole.interface, reversed_steps)
    with pytest.raises(ValueError, match="order"):
        d.Study(snapshot(a), (whole,), (left, right), (v,)).validate(a)


def test_task_identity_retains_wiring_aliases_and_live_outputs():
    from tvm import relay

    x = relay.var("x", shape=(1, 3))
    y = relay.var("y", shape=(1, 3))
    a = assessment(
        tvm.IRModule.from_expr(relay.Tuple([relay.add(x, x), relay.add(x, y), relay.add(y, x)]))
    )
    add = [task(a, "add", c.id, reuse_proof=PROOF) for c in a.report.occurrences]
    assert add[0].digest != add[1].digest == add[2].digest

    first = relay.nn.relu(x)
    second = relay.nn.relu(first)
    graphs = [second, relay.Tuple([first, second]), relay.Tuple([first, relay.nn.relu(x)])]
    fused = [
        task(assessment(tvm.IRModule.from_expr(graph)), "two", "call0", "call1", reuse_proof=PROOF)
        for graph in graphs
    ]
    assert len({t.digest for t in fused}) == 3
    a = assessment(tvm.IRModule.from_expr(graphs[1]))
    r = region(a, "both", "call0", "call1")
    wrong = d.Variant("reversed", r.id, r.interface, (d.Step("two", ("call1", "call0")),))
    with pytest.raises(ValueError, match="order"):
        d.Study(snapshot(a), (r,), (fused[1],), (wrong,)).validate(a)


def test_conflicting_input_views_cannot_share_a_single_region_boundary():
    from tvm import relay

    x = relay.var("x", shape=(1, 4, 4, 4))
    w = relay.var("w", shape=(4, 4, 1, 1))
    outputs = [
        relay.nn.conv2d(x, w, channels=4, kernel_size=(1, 1), data_layout=layout)
        for layout in ("NCHW", "NHWC")
    ]
    a = assessment(tvm.IRModule.from_expr(relay.Tuple(outputs)))
    with pytest.raises(ValueError, match="inconsistent input"):
        region(a, "conflict", "call0", "call1")
