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

"""One logical dense task, alternative physical workloads and verified database replay."""
from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms, tir
from tvm.flex.dispatch import compiler as fc, Resources
from tvm.flex.dispatch.compiler.auto_dense import checked_dense_trace
from tvm.flex.intrin import Catalog
from compiler_fixtures import native
from test_dispatch_x60 import ALL, SUB, FLAGS, graph
from test_x60_schedule import invoked
from test_native_mlt import scheduled
from leaf_fixtures import x60, updates


def make(path, *, mod=None, cpu=SUB, entries=None, scratch=1 << 20, **options):
    if entries is None:
        entries = (
            next(e for e in updates.catalog().entries if e.family == "rvv"),
            x60.kernel(x60.Panel("rvv", 4, 32, 4), 2),
            x60.kernel(x60.Panel("rvv", 4, 16, 2), 1),
            x60.kernel(x60.Panel("ime1", 8, 16, 2), 2),
        )
    base = updates.profile()
    profile = replace(base, catalog=Catalog(entries))
    spec = path / "dense.json"
    spec.write_text(profile.to_json())
    families = ",".join(dict.fromkeys(e.family for e in entries))
    target = FLAGS.format(spec, families).replace("-opt-level=1", "-opt-level=3 -flex-rvv-vlen=256")
    return fc.extract(
        graph(128, 128, 128) if mod is None else mod,
        target,
        protocol="native-mlt",
        toolchain="llvm22",
        numerical="signed-exact",
        resources=Resources("native", 8, scratch, {"all": ALL, "ime": SUB}, True),
        deployment=fc.CPUDeployment(
            {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes=dict.fromkeys(ALL, 32)
        ),
        call_cpu_ids=options.pop("call_cpu_ids", {"call0": cpu}),
        tune_dense=True,
        **options,
    )


def tasks(ex):
    return [t for t in ex.study.tasks if t.id in ex.search_tasks]


def test_catalog_to_dense_tasks(tmp_path):
    ex = make(tmp_path)
    assert len(ex.study.regions) == 1
    assert len(tasks(ex)) == 5
    assert sum(t.schedule == "auto_tensor" for t in tasks(ex)) == 4
    assert sum(t.schedule == "auto_llvm" for t in tasks(ex)) == 1
    assert all(t.execution.cpu_ids == SUB for t in tasks(ex))
    assert all(t.use_meta_schedule for t in tasks(ex))
    plain = fc.build_trivial(ex)
    assert not plain.flex_objects
    assert tuple(invoked(plain)[1].attrs["tir.cpu_affinity"]) == (0,)


def test_tails_and_placement(tmp_path):
    ex = make(tmp_path, mod=graph(128, 121, 119))
    assert [t.schedule for t in tasks(ex)] == ["auto_llvm"]
    assert fc.build_default(ex)
    eight = make(tmp_path, cpu=ALL)
    assert len(tasks(eight)) == 4
    assert all(t.execution.cpu_ids == ALL for t in tasks(eight))
    assert all(t.kernel is None or t.execution.family == "rvv" for t in tasks(eight))


def first(ex, t):
    ctx = fc.dense_context(ex, t.id, seed=17)
    for _ in range(8):
        for sch in scheduled(ctx):
            if t.kernel or "T.parallel" in sch.mod.script():
                return sch
    raise AssertionError(t.id)


def test_all_routes_build_and_replay(tmp_path):
    ex = make(tmp_path)
    folder = tmp_path / "db"
    folder.mkdir()
    db = ms.database.JSONDatabase(work_dir=str(folder))
    for j, t in enumerate(tasks(ex)):
        sch = first(ex, t)
        trial = fc.build_dense_candidate(ex, t.id, sch)
        use, f = invoked(trial)
        assert use.task == t.id
        if not t.kernel:
            assert not trial.flex_objects
        else:
            e = ex.assessment.resolution.profile.catalog.get(t.kernel.id)
            assert set(trial.flex_objects) == ({e.native.library} if e.native.library else set())
            if e.is_panel:
                obj = trial.flex_objects[e.native.library]
                assert e.native.symbol.encode() in obj
                assert not any(
                    alt.is_panel
                    and alt.native.symbol != e.native.symbol
                    and alt.native.symbol.encode() in obj
                    for alt in ex.assessment.resolution.profile.catalog.entries
                )
        assert tuple(f.attrs["tir.cpu_affinity"]) == SUB
        assert "T.parallel" in f.script()
        if t.kernel:
            entry = ex.assessment.resolution.profile.catalog.get(t.kernel.id)
            if entry.is_panel:
                assert entry.native.symbol in f.script()
                zeros = []

                def visit(node):
                    if (
                        isinstance(node, tir.BufferStore)
                        and isinstance(node.value, tir.IntImm)
                        and node.value.value == 0
                    ):
                        zeros.append(node)

                tir.stmt_functor.post_order_visit(f.body, visit)
                assert not zeros
        obs = native(db, ex, t, 2, trace=sch.trace)
        sel = fc.select(ex, [obs], database=db)
        assert not sel.errors
        rep = fc.build(ex, fc.Selection.from_json(sel.to_json()), database=str(folder))
        assert invoked(rep)[0].record == obs.id
        for path, compiled in (("a", trial), ("b", rep)):
            compiled.get_lib().save(str(tmp_path / (path + ".o")))
        assert (tmp_path / "a.o").read_bytes() == (tmp_path / "b.o").read_bytes()


def test_reject_stale_trace_and_mod(tmp_path):
    ex = make(tmp_path)
    a, b = [t for t in tasks(ex) if t.kernel][:2]
    sa = first(ex, a)
    with pytest.raises(ValueError):
        fc.build_dense_candidate(ex, b.id, sa)
    sa.annotate(sa.get_block("root"), "flex.stale", 1)
    with pytest.raises(ValueError):
        fc.build_dense_candidate(ex, a.id, sa)
    with pytest.raises(ValueError):
        fc.build_dense_candidate(ex, a.id, tir.Schedule(ex.tasks[a.id].dispatched[0]))


def test_two_occurrences_different_winners(tmp_path):
    x = relay.var("data", shape=(128, 128), dtype="int8")
    outputs = [
        relay.nn.dense(
            x, relay.const(np.arange(n * 128).reshape(n, 128).astype("int8")), out_dtype="int32"
        )
        for n in (128, 64)
    ]
    ex = make(
        tmp_path,
        mod=tvm.IRModule.from_expr(relay.Function([x], relay.Tuple(outputs))),
        call_cpu_ids={"call0": SUB, "call1": SUB},
    )
    db = ms.database.MemoryDatabase()
    observations = []
    for site, first_family in (("call0", "ime1"), ("call1", "rvv")):
        for t in tasks(ex):
            if t.kernel and any(l.task == t.id and l.calls == (site,) for l in ex.links):
                obs = native(
                    db,
                    ex,
                    t,
                    1 if t.execution.family == first_family else 3,
                    trace=first(ex, t).trace,
                )
                observations.append(obs)
    sel = fc.select(ex, observations, database=db)
    assert not sel.errors
    rebuilt = fc.build(ex, sel, database=db)
    by_id = {t.id: t.execution.family for t in tasks(ex)}
    assert [by_id[i.task] for i in rebuilt.flex_manifest.invocations] == ["ime1", "rvv"]


def test_sampled_spatial_decision_survives_codegen(tmp_path):
    ex = make(tmp_path, entries=(x60.kernel(x60.Panel("ime1", 8, 16, 2), 2),))
    t = next(t for t in tasks(ex) if t.kernel)
    ctx = fc.dense_context(ex, t.id, seed=4)
    sketch = ctx.generate_design_space()[0]
    inst, decisions = sketch.trace.as_json()
    assert len(decisions) == 2
    for rows in (1, 4):
        sch = tir.Schedule(ex.tasks[t.id].dispatched[0])
        decisions[0][1] = [16 // rows, rows]
        decisions[1][1] = [1, 2, 4]
        tir.schedule.Trace.apply_json_to_schedule([inst, decisions], sch)
        sch.enter_postproc()
        assert all(p.apply(sch) for p in ctx.space_generator.postprocs)
        factory = fc.build_dense_candidate(ex, t.id, sch)
        factory.get_lib().save(str(tmp_path / f"{rows}.o"))
    assert (tmp_path / "1.o").read_bytes() != (tmp_path / "4.o").read_bytes()


def test_fixed_and_searched_scratch_are_accounted_separately(tmp_path):
    entries = (x60.kernel(x60.Panel("ime1", 8, 16, 2), 2),)
    ex = make(tmp_path, entries=entries, scratch=4095)
    assert not any(t.kernel for t in tasks(ex))
    ex = make(tmp_path, entries=entries, scratch=4096)
    assert any(t.kernel for t in tasks(ex))
    assert invoked(fc.build_default(ex))[0].task.startswith("scalar.")
    ex = make(tmp_path, entries=entries, scratch=8192)
    assert invoked(fc.build_default(ex))[0].task.startswith(entries[0].id + ".")


def _parallel_trace(ex, t, limit):
    """Replay the native LLVM sketch with the parallel hint mutated from its cap.

    A prefix of 2 comes from the outer M split. RewriteParallelVectorizeUnroll
    also fuses the next N loop, yielding 8 iterations for the four workers.
    """
    ctx = fc.dense_context(ex, t.id, seed=17)
    raw, decisions = ctx.generate_design_space()[0].trace.as_json()
    (hint,) = [i for i in raw if i[0] == "Annotate" and i[2] == ["meta_schedule.parallel"]]
    hint[1][1] = limit
    sch = tir.Schedule(ctx.mod, seed=1)
    tir.schedule.Trace.apply_json_to_schedule([raw, decisions], sch)
    sch.enter_postproc()
    assert all(p.apply(sch) for p in ctx.space_generator.postprocs)
    return sch


def test_mutated_parallel_bound_reaches_native_replay(tmp_path):
    ex = make(tmp_path)
    t = next(t for t in tasks(ex) if not t.kernel)
    sch = _parallel_trace(ex, t, 2)
    trial = fc.build_dense_candidate(ex, t.id, sch)
    assert tuple(invoked(trial)[1].attrs["tir.cpu_affinity"]) == SUB
    folder = tmp_path / "db"
    folder.mkdir()
    db = ms.database.JSONDatabase(work_dir=str(folder))
    obs = native(db, ex, t, 2, trace=sch.trace)
    sel = fc.select(ex, [obs], database=db)
    assert not sel.errors
    rep = fc.build(ex, fc.Selection.from_json(sel.to_json()), database=str(folder))
    assert invoked(rep)[0].record == obs.id
    assert tvm.ir.structural_equal(invoked(trial)[1], invoked(rep)[1])


def test_mutated_parallel_bound_is_not_an_arbitrary_annotation(tmp_path):
    ex = make(tmp_path)
    t = next(t for t in tasks(ex) if not t.kernel)
    for bad in (3, 1024):
        # Both hints yield evenly parallel TIR here. Neither could be supplied
        # by MutateParallel for this shape and the default LLVM generator.
        sch = _parallel_trace(ex, t, bad)
        with pytest.raises(ValueError, match="outside the declared"):
            fc.build_dense_candidate(ex, t.id, sch)
    sch = _parallel_trace(ex, t, 2)
    data = sch.trace.as_json()
    (vec,) = [i for i in data[0] if i[0] == "Annotate" and i[2] == ["meta_schedule.vectorize"]]
    vec[1][1] *= 2
    with pytest.raises(ValueError, match="outside the declared"):
        checked_dense_trace(ex, t, data)
