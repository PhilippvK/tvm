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

"""The native TuneContext owns one deterministic serial policy, including all union branches."""

import tvm
from tvm import meta_schedule as ms, tir
from tvm.flex.dispatch import space

from compiler_fixtures import dense_graph, extract, fc, get_task, one_dense


def test_native_context_and_clone_generate_the_same_bounded_set():
    plan = space.create(extract(one_dense(m=12)), space.Config(max_schedules=9), seed=23)
    for ctx in plan.contexts:
        native = ctx.context
        generator = native.space_generator
        assert isinstance(generator, ms.space_generator.SpaceGeneratorUnion)
        assert len(generator.postprocs) == len(generator.mutator_probs) == 1
        assert len(generator.space_generators) == 2
        assert all(not g.mutator_probs and not g.postprocs for g in generator.space_generators)
        initial = native.generate_design_space()
        assert 1 < len(initial) <= 9
        assert [x.trace.as_json() for x in initial] == [
            x.trace.as_json() for x in native.clone().generate_design_space()
        ]
        for sch in initial:
            assert not any(
                i.kind.name in ("Tensorize", "EnterPostproc", "Parallel", "Bind")
                for i in sch.trace.insts
            )
            sch.enter_postproc()
            assert generator.postprocs[0].apply(sch)
        report = ctx.generate()
        assert len(report.candidates) + len(report.duplicates) + len(report.rejected) == len(
            initial
        )
        assert not report.rejected
        assert {candidate.rule for candidate in report.candidates} == {"serial", "tiled"}
        assert len(set(c.digest for c in report.candidates)) == len(report.candidates)
        assert report.summary == ctx.generate().summary
        for candidate in report.candidates:
            assert len(candidate.trace.decisions) == int(candidate.rule == "tiled")
            assert "EnterPostproc" in str(candidate.trace.as_json())
            sch = tir.Schedule(native.mod, seed=1, debug_mask="all")
            candidate.trace.apply_to_schedule(sch, remove_postproc=False)
            tvm.ir.assert_structural_equal(candidate.mod, sch.mod)


def test_control_traces_remain_independent_of_generation():
    base = extract(one_dense())
    generated = space.create(base, space.Config(union=False, mutate_rows=False), seed=32)
    assert all(not context.context.space_generator.mutator_probs for context in generated.contexts)
    task = get_task(base, "call0.i8_multi4")
    assert fc.kernel_trace(base, task.id).insts
    assert get_task(generated.extraction, "call0.i8_multi4").id != task.id
    assert fc.build_default(generated.extraction).flex_manifest.source == base.source


def test_handover_calls_and_exclusions_are_accounted_once():
    initial = extract(dense_graph(handover=True))
    original = initial.study.to_json()
    plan = space.create(initial, seed=17)
    assert original == initial.study.to_json()
    ex = plan.extraction
    assert len(plan.contexts) == 6
    assert space.Manifest.from_json(plan.manifest.to_json()) == plan.manifest
    assert {t for c in plan.contexts for t in c.tasks} == set(ex.search_tasks)
    for context in plan.contexts:
        assert isinstance(context.context, ms.TuneContext)
        assert context.context.task_name == context.id
        assert context.context.num_threads == 1
        assert context.context.search_strategy is None
        assert context.context.target.kind.name == "llvm"
        assert len(context.tasks) == 1
        task = context.tasks[0]
        assert context.links == tuple(link for link in ex.links if link.task == task)
        assert plan.for_task(task) is context
        assert tvm.ir.structural_equal(context.context.mod, ex.tasks[task].dispatched[0])
    assert get_task(ex, "call2.scalar").id in plan.manifest.excluded
    assert plan.manifest.excluded[get_task(ex, "call2.scalar").id] == "simple"
    assert plan.manifest.excluded[get_task(ex, "call0.trivial").id] == "control"
    assert plan.manifest.excluded[get_task(ex, "call0.default").id] == "control"
    assert "call3.i8_dot4" not in {v.id for v in ex.study.variants}
    assert set(plan.manifest.excluded).isdisjoint(ex.search_tasks)
    assert set(plan.manifest.excluded).union(ex.search_tasks) == set(ex.tasks)
    assert get_task(ex, "call0.default") == get_task(initial, "call0.default")
    assert get_task(ex, "call0.trivial") == get_task(initial, "call0.trivial")


def test_classification_survives_round_trip_without_changing_the_inputs():
    study = space.create(extract(one_dense()), seed=29)
    ctx = study.for_task(get_task(study.extraction, "call0.scalar").id)
    initial = ctx.context.generate_design_space()[0]
    original = initial.trace.as_json()
    bad = initial.copy()
    bad.unannotate(bad.get_block("flex_dense"), "flex.generator")
    report = ctx.process([initial, initial.copy(), bad])
    assert len(report.candidates) == len(report.rejected) == len(report.duplicates) == 1
    assert report.duplicates[0].duplicate_of == 0
    assert "owner" in report.rejected[0].rejection
    assert report.summary == space.Summary.from_json(report.summary.to_json())
    assert initial.trace.as_json() == original


def test_no_exact_row_tiles_has_an_explicit_reason():
    config = space.Config(rules=("tiled",), row_tiles=(5,), unroll=())
    study = space.create(extract(one_dense()), config, seed=8)
    for ctx in study.contexts:
        report = ctx.generate()
        assert not report.candidates and not report.duplicates
        assert {o.task for o in report.rejected} == set(ctx.tasks)
        assert all("exact row" in o.rejection for o in report.rejected)
