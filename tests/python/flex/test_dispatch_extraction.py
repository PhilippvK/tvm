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

"""Extract native modules without losing alternatives, occurrences or controls."""


import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.flex import dispatch as d

from compiler_fixtures import CPU, PROOF, dense_graph, extract, find, get_task, one_dense


def test_native_extraction_keeps_the_three_handover_shapes(monkeypatch):
    def no_generator(*args, **kwargs):
        pytest.fail("Extraction must not register tile implementations")

    monkeypatch.setattr("tvm.flex.intrin.tensorize.register", no_generator)
    mod = dense_graph(handover=True)
    before = tvm.ir.save_json(mod)
    ex = extract(mod)
    assert tvm.ir.save_json(mod) == before
    ex.study.validate(ex.assessment)
    assert len(ex.study.regions) == 4
    ids = {v.id for v in ex.study.variants}
    assert {
        "call0.default",
        "call0.trivial",
        "call0.scalar",
        "call0.i8_dot4",
        "call0.i8_multi4",
    } <= ids
    assert "call1.i8_dot4" in ids and "call1.i8_multi4" not in ids
    assert {"call2.default", "call3.default"} <= ids
    assert not any(v.startswith(("call2.i8_", "call3.i8_")) for v in ids)
    assert get_task(ex, "call0.default").kernel.id == "i8_multi4"
    assert get_task(ex, "call0.trivial").kernel is None
    assert get_task(ex, "call3.default").kernel is None
    assert set(ex.tasks) == {t.id for t in ex.study.tasks}
    for t in ex.study.tasks:
        native = ex.tasks[t.id]
        assert isinstance(native, ms.ExtractedTask)
        assert native.group == t.compute
        assert len(native.dispatched) == 1 and native.dispatched[0]["main"].attrs["tir.noalias"]
        script = native.dispatched[0].script()
        if t.kernel:
            assert t.kernel.id in script
        assert "pragma_import" not in script
        assert len(t.tir) == 64
    assert d.Study.from_json(ex.study.to_json()) == ex.study
    assert ex.study.to_json() == extract(mod).study.to_json()


def test_source_and_task_mapping_before_any_cache_merge():
    exact = extract()
    ex = extract(reuse_proof=PROOF)
    a, b, c = ex.assessment.report.occurrences
    assert len({a.workload_id, b.workload_id, c.workload_id}) == 1
    assert len(ex.assessment.report.outputs) == 4
    assert get_task(exact, "call0.scalar").id != get_task(exact, "call1.scalar").id
    assert get_task(ex, "call0.scalar").id == get_task(ex, "call1.scalar").id
    assert get_task(ex, "call0.i8_multi4").id == get_task(ex, "call1.i8_multi4").id
    assert get_task(ex, "call0.scalar").id != get_task(ex, "call2.scalar").id
    assert "call2.i8_multi4" not in {v.id for v in ex.study.variants}
    assert any(
        reason.code == "packing"
        for match in ex.assessment.layers[2].candidates
        for reason in match.reasons
    )
    assert {link.calls for link in ex.links} == {("call0",), ("call1",), ("call2",)}
    assert all(link.count == 1 and link.task in ex.tasks for link in ex.links)
    assert len(ex.links) == sum(len(v.steps) for v in ex.study.variants)
    assert ex.tasks[get_task(ex, "call0.scalar").id].weight == 2


def test_bound_weights_and_runtime_evidence_are_frozen():
    mod = one_dense(dynamic=True)
    value = np.arange(32, dtype="int8").reshape(4, 8)
    before = value.copy()
    ex = extract(mod, params={"w": value})
    assert get_task(ex, "call0.i8_multi4").packing
    np.testing.assert_array_equal(value, before)
    assert len(mod["main"].params) == 2
    value.fill(7)
    assert ex.study.snapshot.source != extract(mod, params={"w": value}).study.snapshot.source
    assert ex.study == extract(mod, params={"w": before}).study


def test_tiny_work_is_preserved_when_excluded_from_search():
    mod = one_dense(m=1, n=1, k=4)
    ex = extract(mod)
    assert not ex.search_tasks
    assert {"call0.default", "call0.trivial", "call0.scalar", "call0.i8_dot4"} <= {
        v.id for v in ex.study.variants
    }
    assert ex.study.regions[0].fallback == "call0.default"
    full = extract(mod, include_simple_tasks=True)
    assert get_task(full, "call0.scalar").id in full.search_tasks
    assert get_task(full, "call0.default").id not in full.search_tasks
    assert get_task(full, "call0.trivial").id not in full.search_tasks


def test_plain_and_unplanned_paths_are_unchanged():
    mod = one_dense()
    with pytest.raises(ValueError, match="flex_cpu"):
        extract(mod, target="llvm")
    (orig,) = ms.relay_integration.extract_tasks(mod, CPU, {}, include_simple_tasks=True)
    (scalar,) = ms.relay_integration.extract_tasks(
        mod, CPU.split(" -intrinsics")[0], {}, include_simple_tasks=True
    )
    assert "flex_packed_dense" in orig.task_name and "flex_packed_dense" not in scalar.task_name
    assert len(orig.dispatched) == len(scalar.dispatched) == 1


def test_native_python_constructor_accepts_the_fork_group():
    ex = extract(one_dense())
    t = next(iter(ex.tasks.values()))
    args = (t.task_name, t.mod, t.target, t.dispatched, 2)
    default = ms.ExtractedTask(*args)
    assert default.group == "" and default.weight == 2
    assert ms.ExtractedTask(*args, group="probe").group == "probe"
