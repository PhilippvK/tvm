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

"""Arithmetic before Tensorize, exact convolution choices at deployment."""
from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, relay, tir
from tvm.flex.dispatch import compiler as fc

from crt_fixtures import code, compiled
from test_crt_qacc import menu_for, option, extract
from test_crt_qnn import choose, conv, crt, graph
from test_crt_space import layer
from test_x60_spatial_placement import extract as linux_graph, candidates as choices


def operators(mod):
    calls = []

    def visit(node):
        if isinstance(node, tir.Call) and node.op.name == "tir.call_extern":
            calls.append(node.args[0].value)

    tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    return calls


def make(tmp_path, axis, launch, mode, size, stride, outputs):
    pad = (1, 2, 1, 0) if size == 3 else (0, 0, 0, 0)
    mod, x, y = conv(7, size, stride, pad, -9, n=outputs, point=31)
    menu = menu_for(mod, qacc_reduction=mode)
    impl = option(menu, axis, launch, "direct" if size == 1 else "local")
    ex = extract(tmp_path, mod, menu, [impl])
    t, mapping = choose(ex)
    return ex, t, mapping, x, y


@pytest.mark.parametrize(
    "axis,launch,mode,size,stride,n",
    [
        ("positions", 2, "initialize", 3, 1, 7),  # only 35 of 48 positions are valid
        ("positions", 0, "update", 3, 1, 19),
        ("channels", 0, "initialize", 1, 2, 32),  # strided view, never flat M*K
        ("channels", 2, "update", 1, 1, 16),
    ],
)
def test_exact_crt(tmp_path, axis, launch, mode, size, stride, n):
    ex, task, mapping, x, y = make(tmp_path, axis, launch, mode, size, stride, n)
    (space,) = fc.convolution_spaces(ex, "call0")
    assert space.task_ids == (task.id,)
    assert isinstance(space.context.space_generator, ms.space_generator.SpaceGeneratorUnion)
    assert len(space.context.space_generator.postprocs) == 1
    assert len(space.context.space_generator.mutator_probs) == 1
    assert not operators(space.context.mod)
    original = tvm.ir.save_json(space.context.mod)
    points = space.candidates()
    assert points and len({p.key for p in points}) == len(points)
    assert {p.task for p in points} == {task.id}
    chosen = points[0]
    assert chosen.access == ("view" if size == 1 else "local")
    assert chosen.private_bytes == task.private_bytes
    assert chosen.symbols == tuple(operators(chosen.mod))
    assert len(chosen.symbols) == 1
    assert sum(i.kind.name == "Tensorize" for i in chosen.trace.insts) == 1
    assert tvm.ir.structural_equal(space.context.mod, tvm.ir.load_json(original))
    replay = tir.Schedule(space.context.mod)
    chosen.trace.apply_to_schedule(replay, remove_postproc=False)
    tvm.ir.assert_structural_equal(replay.mod, chosen.mod)
    factory = fc.build_convolution_candidate(ex, mapping, schedules={"call0": chosen})
    (inv,) = factory.flex_manifest.invocations
    assert (inv.candidate, inv.task) == (chosen.key, task.id)
    assert chosen.symbols[0] in code(tmp_path, factory)
    compiled(tmp_path, factory, x, y, launch)


def test_native_activation_product_and_output(tmp_path):
    ex, task, mapping, x, y = layer(tmp_path)
    (space,) = fc.convolution_spaces(ex, "call0")
    assert not operators(space.context.mod)
    p = space.candidates()[0]
    names = [a[0] for kind, _, a, _ in p.trace.as_json()[0] if kind == "Tensorize"]
    assert len(set(names)) >= 3
    assert len(operators(p.mod)) >= 3
    factory = fc.build_convolution_candidate(ex, mapping, schedules={"call0": p})
    c = code(tmp_path, factory)
    assert all(symbol in c for symbol in p.symbols)
    compiled(tmp_path, factory, x, y, 2)
    assert task.private_bytes == p.private_bytes


def test_reject_bad_history_and_unmatched_branch(tmp_path):
    ex, task, mapping, _, _ = layer(tmp_path)
    (space,) = fc.convolution_spaces(ex, "call0")
    sch = tir.Schedule(space.context.mod)
    sch.enter_postproc()
    (guard,) = space.context.space_generator.postprocs
    assert not guard.apply(sch)
    a, b = space.candidates()[:2]
    db = ms.database.MemoryDatabase()
    for bad in (
        replace(a, trace=b.trace),
        replace(a, mod=b.mod),
        replace(a, symbols=()),
        replace(a, private_bytes=0),
        replace(a, task="another"),
    ):
        with pytest.raises(ValueError):
            fc.build_convolution_candidate(ex, mapping, schedules={"call0": bad})
        with pytest.raises(ValueError):
            space.commit(db, bad, [0.1])
    assert len(db) == 0
    space.commit(db, a, [0.003, 0.001, 0.002])
    space.commit(db, b, [0.001])
    assert space.best(db).key == b.key
    for changes in (dict(launch=0), dict(vector=False), dict(zero=33)):
        other, _, newmap, _, _ = layer(tmp_path, **changes)
        (different,) = fc.convolution_spaces(other, "call0")
        with pytest.raises(ValueError):
            different.best(db)
        with pytest.raises(ValueError):
            fc.build_convolution_candidate(other, newmap, schedules={"call0": a})
    snapshot = ex.study.snapshot
    smaller = replace(snapshot.resources, scratch_bytes=2 * a.private_bytes - 1)
    with pytest.raises(ValueError):
        fc.convolution_spaces(
            replace(ex, study=replace(ex.study, snapshot=replace(snapshot, resources=smaller))),
            "call0",
            task_ids=(task.id,),
        )


def test_depthwise_is_a_different_reduction(tmp_path):
    x = relay.var("x", shape=(1, 5, 6, 6), dtype="int8")
    w = relay.const(np.arange(54, dtype="int8").reshape(3, 3, 6, 1))
    q = relay.qnn.op.conv2d(
        x,
        w,
        relay.const(-11),
        relay.const(0),
        relay.const(1.0),
        relay.const(1.0),
        kernel_size=(3, 3),
        channels=6,
        groups=6,
        data_layout="NHWC",
        kernel_layout="HWOI",
        padding=(1, 1, 1, 1),
        out_dtype="int32",
    )
    ex = graph(tmp_path, tvm.IRModule.from_expr(q), crt(fused=False))
    task, _ = choose(ex)
    with pytest.raises(ValueError, match="depthwise|channel-wise"):
        fc.convolution_spaces(ex, "call0", task_ids=(task.id,))


def test_per_call_and_per_layout_linux(tmp_path):
    ex = linux_graph(tmp_path)
    spaces = {call: fc.convolution_spaces(ex, call) for call in ("call0", "call2")}
    assert [len(v) for v in spaces.values()] == [1, 6]
    assert len({s.contract for group in spaces.values() for s in group}) == 7
    with pytest.raises(ValueError, match="panel"):
        fc.convolution_spaces(ex, "call0", task_ids=(choices(ex, "call0")["rvv", 4, "NHWC"].id,))
    selected = {}
    tasks = {"call1": next(iter(choices(ex, "call1").values())).id}
    for call, key in [("call0", ("ime1", 4, "NHWC")), ("call2", ("rvv", 8, "NCHW"))]:
        task = choices(ex, call)[key]
        tasks[call] = task.id
        (space,) = [s for s in spaces[call] if task.id in s.task_ids]
        selected[call] = p = space.candidates()[0]
        assert len(p.symbols) == (2 if key[0] == "ime1" else 1)
        assert not operators(space.context.mod)
        assert p.access == "local"
    f = fc.build_convolution_candidate(ex, tasks, schedules=selected)
    for inv in f.flex_manifest.invocations:
        if inv.call in selected:
            p = selected[inv.call]
            assert inv.candidate == p.key
            (prim,) = f.function_metadata[inv.symbol].tir_primfuncs.values()
            assert all(symbol in prim.script() for symbol in p.symbols)
    with pytest.raises(ValueError):
        fc.build_convolution_candidate(ex, tasks, schedules={"call0": selected["call2"]})


def competing(tmp_path, *, mode="update"):
    from leaf_fixtures import pie

    mod, x, y = conv(16, 3, 1, (1, 1, 1, 1), -5, n=16, point=19)
    menu = menu_for(mod, qacc_reduction=mode)
    impl = option(menu, "positions", 2)
    entries = [
        replace(
            pie.qacc(144, "positions", reduction=mode, loop=pie.loop_parameters("sw", body)),
            id=label,
        )
        for label, body in (("unit_a", 32), ("unit_b", 128))
    ]
    ex = extract(
        tmp_path,
        mod,
        menu,
        [replace(impl, crt=replace(impl.crt, kernel=e.id)) for e in entries],
        profile=pie.profile(entries, workers=2),
    )
    return ex, [t.id for t in ex.study.tasks if t.kernel], x, y


@pytest.mark.parametrize("mode", ["update", "initialize"])
def test_competing_product_branches_in_both_orders(tmp_path, mode):
    ex, ids, x, y = competing(tmp_path, mode=mode)
    assert len(ids) == 2
    (a,) = fc.convolution_spaces(ex, "call0", task_ids=ids)
    (b,) = fc.convolution_spaces(ex, "call0", task_ids=ids[::-1])
    assert a.contract == b.contract
    by_task = {}
    for space in (a, b):
        points = space.candidates()
        assert {p.task for p in points} == set(ids)
        for p in points:
            assert p.symbols == tuple(operators(p.mod)) and len(p.symbols) == 1
            by_task.setdefault(p.task, set()).add(p.symbols[0])
            assert ("meta_schedule.tiling_structure" in str(p.trace)) == (mode == "update")
    assert len(set.union(*by_task.values())) == 2
    for p in [next(p for p in a.candidates() if p.task == t) for t in ids]:
        result = fc.build_convolution_candidate(
            ex, {k: p.task for k in ex.source.preserved}, schedules={"call0": p}
        )
        body = code(tmp_path, result)
        assert [s for s in set.union(*by_task.values()) if s in body] == list(p.symbols)
        compiled(tmp_path, result, x, y, 2)


def test_native_json_and_evolution(tmp_path):
    """Use a tiny real population. Only synthetic history tests get a label."""
    ex, ids, x, y = competing(tmp_path)
    (space,) = fc.convolution_spaces(
        ex,
        "call0",
        seed=37,
        search_strategy=lambda: ms.search_strategy.EvolutionarySearch(
            population_size=16, init_min_unmeasured=8, genetic_num_iters=1
        ),
    )
    ctx = space.context
    memory = ms.database.MemoryDatabase()
    ctx.pre_tuning(
        8,
        num_trials_per_iter=8,
        design_spaces=ctx.generate_design_space(),
        database=memory,
        cost_model=ms.cost_model.RandomModel(seed=37),
    )
    try:
        batch = ctx.generate_measure_candidates()
        assert batch
        points = [space.resolve(candidate.sch) for candidate in batch]
        assert {p.task for p in points} <= set(ids)
        assert any(p.key not in {q.key for q in space.candidates()} for p in points)
    finally:
        ctx.post_tuning()
    assert len(memory) == 0
    p = points[0]
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    space.commit(db, p, [0.001])
    del db
    (again,) = fc.convolution_spaces(ex, "call0", seed=3, task_ids=ids[::-1])
    win = again.best(ms.database.JSONDatabase(work_dir=str(tmp_path)))
    assert win.key == p.key
    result = fc.build_convolution_candidate(
        ex, {k: p.task for k in ex.source.preserved}, schedules={"call0": win}
    )
    compiled(tmp_path, result, x, y, 2)


@pytest.mark.parametrize("pack", [True, False])
@pytest.mark.parametrize("finish", ["hoisted", "pie_vector", None])
def test_each_stage_is_independent(tmp_path, pack, finish):
    mod, x, y = conv(16, 3, 1, (1, 1, 0, 2), -7, point=-45, n=24)
    menu = menu_for(mod, qacc_reduction="update")
    impl = option(menu, "positions", 2)
    spec = replace(impl.crt, pack_input="pie_zip" if pack else None, requantize=finish)
    ex = extract(tmp_path, mod, menu, [replace(impl, crt=spec)])
    _, mapping = choose(ex)
    (space,) = fc.convolution_spaces(ex, "call0")
    p = space.candidates()[-1]
    assert len(p.symbols) == 1 + int(pack) + int(finish is not None) + int(finish == "pie_vector")
    result = fc.build_convolution_candidate(ex, mapping, schedules={"call0": p})
    compiled(tmp_path, result, x, y, 2)


def test_standalone_lowering_is_the_deployed_program(tmp_path):
    ex, _, mapping, _, _ = layer(tmp_path)
    (space,) = fc.convolution_spaces(ex, "call0")
    p = space.candidates()[0]
    mod = space.lower(p)
    assert tuple(operators(mod)) == p.symbols
    f = fc.build_convolution_candidate(ex, mapping, schedules={"call0": p})
    (inv,) = f.flex_manifest.invocations
    (deployed,) = f.function_metadata[inv.symbol].tir_primfuncs.values()
    with tvm.transform.PassContext(opt_level=0, config=dict(ex.config)):
        after_passes = tvm.lower(mod)["main"]
    tvm.ir.assert_structural_equal(after_passes.body, deployed.body, map_free_vars=True)
    with pytest.raises(ValueError):
        space.lower(replace(p, private_bytes=1))


def test_transform_registration_precedes_native_history_loading(tmp_path):
    """JSONDatabase eagerly reconstructs Tensorize instructions before query."""
    from tvm.flex.dispatch.compiler.convolution_plan import groups

    mod, _, _ = conv(16, 3, 1, (1, 1, 0, 2), -7, point=-113, n=24)
    menu = menu_for(mod, qacc_reduction="initialize")
    impl = option(menu, "positions", 2)
    spec = replace(impl.crt, pack_input="pie_zip", requantize="pie_vector")
    ex = extract(tmp_path, mod, menu, [replace(impl, crt=spec)])
    (space,) = fc.convolution_spaces(ex, "call0")
    # Do not generate any postprocessed candidates before the lookup.
    (region,) = next(iter(groups(ex, "call0").values()))
    for name in (
        region.name,
        f"flex_pack_{region.pack.digest}_144_16_15",
        "flex_rescale_" + region.finish.digest,
        f"flex_scatter_{region.finish.digest}_24",
    ):
        assert tir.TensorIntrin.get(name, allow_missing=True) is not None


def test_mixed_update_and_overwrite_in_one_union(tmp_path):
    """The same physical reduction can use different matching rules and pack stages."""
    from leaf_fixtures import pie

    mod, x, y = conv(16, 3, 1, (1, 1, 1, 1), -5, n=16, point=19)
    menu = menu_for(mod, qacc_reduction="update")
    impl = option(menu, "positions", 2)
    entries = [
        replace(pie.qacc(144, "positions", reduction=mode), id="contract_" + mode)
        for mode in ("update", "initialize")
    ]
    plans = [
        replace(impl, crt=replace(impl.crt, kernel=e.id, pack_input=mode))
        for e in entries
        for mode in (None, "pie_zip")
    ]
    ex = extract(tmp_path, mod, menu, plans, profile=pie.profile(entries, workers=2))
    ids = [t.id for t in ex.study.tasks if t.kernel]
    assert len(ids) == 4
    (forward,) = fc.convolution_spaces(ex, "call0", task_ids=ids)
    (reverse,) = fc.convolution_spaces(ex, "call0", task_ids=ids[::-1])
    assert forward.contract == reverse.contract
    for pool in (forward, reverse):
        assert len(pool.context.space_generator.postprocs) == 1
        found = {}
        for point in pool.candidates():
            update = "meta_schedule.tiling_structure" in str(point.trace)
            found.setdefault(point.task, set()).add((update, len(point.symbols)))
        assert set(found) == set(ids)
        assert sorted(tuple(v) for v in found.values()) == [
            ((False, 1),),
            ((False, 2),),
            ((True, 1),),
            ((True, 2),),
        ]
    db = ms.database.MemoryDatabase()
    for i, task in enumerate(ids):
        selected = next(p for p in forward.candidates() if p.task == task)
        forward.commit(db, selected, [4 - i])
        fresh = reverse.best(db)
        assert fresh.key == selected.key and fresh.task == task
        factory = fc.build_convolution_candidate(
            ex, dict.fromkeys(ex.source.preserved, task), schedules={"call0": fresh}
        )
        compiled(tmp_path, factory, x, y, 2)


@pytest.mark.parametrize("kind", ["duplicate", "arguments", "target", "missing", "duration"])
def test_convolution_history_rejects_mismatched_trials(tmp_path, kind):
    ex, _, _, _, _ = layer(tmp_path)
    (space,) = fc.convolution_spaces(ex, "call0")
    db = ms.database.MemoryDatabase()
    p = space.candidates()[0]
    mod = space.context.mod
    if kind == "missing":
        with pytest.raises(ValueError, match="missing matching convolution"):
            space.best(db)
        return
    if kind == "duplicate":
        space.commit(db, p, [0.1])
    target = tvm.target.Target("llvm") if kind == "target" else space.context.target
    params = [] if kind == "arguments" else ms.arg_info.ArgInfo.from_prim_func(mod["main"])
    times = [0.0001, -0.0001] if kind == "duration" else [0.002]
    record = ms.database.TuningRecord(p.trace, db.commit_workload(mod), times, target, params)
    db.commit_tuning_record(record)
    with pytest.raises(ValueError, match="duplicate|unmatched"):
        space.best(db)


@pytest.mark.parametrize(
    "scheduled_call,default_first", [("call0", False), ("call2", False), ("call2", True)]
)
def test_fixed_control_survives_beside_native_occurrence(tmp_path, scheduled_call, default_first):
    """Selecting a trace for one convolution must preserve its fixed sibling and layout edge."""
    from test_x60_spatial_placement import candidate

    ex = linux_graph(tmp_path)
    mapping = candidate(ex)
    if default_first:
        first = next(i for i in fc.build_default(ex).flex_manifest.invocations if i.call == "call0")
        mapping["call0"] = first.task
    fixed = fc.build_spatial_candidate(ex, mapping)
    task = mapping[scheduled_call]
    (space,) = fc.convolution_spaces(ex, scheduled_call, task_ids=[task])
    point = space.candidates()[0]
    mixed = fc.build_convolution_candidate(ex, mapping, schedules={scheduled_call: point})
    before = fixed.flex_manifest.invocations
    after = mixed.flex_manifest.invocations
    assert {step.call for step in after} == {None, "call0", "call1", "call2"}
    assert mixed.flex_objects == fixed.flex_objects
    assert len(before) == len(after) == 4
    for a, b in zip(before, after):
        assert (a.call, a.task) == (b.call, b.task)
        if b.call == scheduled_call:
            assert b.candidate == point.key and b.candidate != a.candidate
            continue
        assert b.candidate == a.candidate
        (left,) = fixed.function_metadata[a.symbol].tir_primfuncs.values()
        (right,) = mixed.function_metadata[b.symbol].tir_primfuncs.values()
        assert tvm.ir.structural_equal(left.body, right.body, map_free_vars=True)
