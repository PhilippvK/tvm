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

"""An ownership check must fail before applying any irreversible tensorization step."""

import pytest
import tvm
from tvm import tir
from tvm.flex.dispatch import space

from compiler_fixtures import extract, get_task, one_dense


def packed_context():
    plan = space.create(extract(one_dense(m=12)), seed=7)
    return plan.for_task(get_task(plan.extraction, "call0.i8_multi4").id)


@pytest.mark.parametrize(
    "damage,reason",
    [
        ("digest", "metadata"),
        ("owner", "owner"),
        ("storage", "scope"),
        ("layout", "shape"),
        ("fuse", "schedule"),
        ("parallel", "schedule"),
        ("extra_tile", "schedule"),
        ("lost", "owner"),
    ],
)
def test_bad_annotation_or_loop_change_is_rejected_without_partial_update(damage, reason):
    ctx = packed_context()
    sch = ctx.context.generate_design_space()[0]
    block = sch.get_block("flex_packed_dense")
    if damage == "digest":
        sch.unannotate(block, "flex.kernel_digest")
        sch.annotate(block, "flex.kernel_digest", "corrupt")
    elif damage == "owner":
        sch.annotate(sch.get_block("root"), "flex.generator", "wrong")
    elif damage == "lost":
        sch.unannotate(block, "flex.generator")
    elif damage == "storage":
        sch.cache_read(block, 0, "local")
    elif damage == "layout":
        sch.transform_layout(block, ("read", 1), lambda i, j, l, k: (j, i, l, k))
    elif damage == "fuse":
        sch.fuse(*sch.get_loops(block)[:2])
    elif damage == "parallel":
        sch.parallel(sch.get_loops(block)[0])
    elif damage == "extra_tile":
        sch.split(sch.get_loops(block)[-1], factors=[None, 2])
    sch.enter_postproc()
    original = sch.mod
    assert reason in ctx.diagnose(sch)
    assert not ctx.context.space_generator.postprocs[0].apply(sch)
    tvm.ir.assert_structural_equal(original, sch.mod)


def test_row_mutator_preserves_tile_contract_and_is_replayable():
    ctx = packed_context()
    gen = ctx.context.space_generator
    mutate = next(iter(gen.mutator_probs))
    schedules = ctx.context.generate_design_space()
    plain = next(s for s in schedules if not s.trace.decisions)
    assert mutate.apply(plain.trace) is None
    tiled = next(s for s in schedules if s.trace.decisions)
    changed = mutate.apply(tiled.trace)
    assert changed is not None and changed.as_json() != tiled.trace.as_json()
    replay = tir.Schedule(ctx.context.mod, seed=19, debug_mask="all")
    changed.apply_to_schedule(replay, remove_postproc=False)
    replay.enter_postproc()
    assert ctx.diagnose(replay) is None
    assert gen.postprocs[0].apply(replay)
    assert "flex_uk_" in replay.mod.script()
    assert not gen.postprocs[0].apply(replay)


def test_postproc_requires_a_single_boundary_and_only_declared_instructions():
    ctx = packed_context()
    postproc = ctx.context.space_generator.postprocs[0]
    no_boundary, extra, repeated = ctx.context.generate_design_space()[:3]
    assert not postproc.apply(no_boundary)
    extra.get_block("root")
    extra.enter_postproc()
    assert not postproc.apply(extra)
    repeated.enter_postproc()
    repeated.enter_postproc()
    assert not postproc.apply(repeated)


def test_disabled_mutation_rejects_an_unemitted_factor():
    plan = space.create(
        extract(one_dense(m=12)),
        space.Config(
            rules=("tiled",),
            orders=("mn",),
            row_tiles=(1, 3),
            unroll=(),
            max_schedules=1,
            mutate_rows=False,
        ),
        seed=3,
    )
    ctx = plan.for_task(get_task(plan.extraction, "call0.scalar").id).context
    (sch,) = ctx.generate_design_space()
    (sample,) = sch.trace.decisions
    factor = 3 if int(sch.trace.decisions[sample][-1]) == 1 else 1
    trace = sch.trace.with_decision(sample, [12 // factor, factor], remove_postproc=True)
    changed = tir.Schedule(ctx.mod)
    trace.apply_to_schedule(changed, remove_postproc=False)
    changed.enter_postproc()
    assert not ctx.space_generator.postprocs[0].apply(changed)
