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

"""Context boundaries and deterministic task contracts for serial FLEX schedules."""

from dataclasses import replace

import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.flex.dispatch import space

from compiler_fixtures import CPU, PROOF, dense_graph, extract, get_task, one_dense, pair_dense
from dispatch_fixtures import FLOAT, conv_graph
from space_fixtures import option_target


def test_equal_tir_has_independent_constant_and_abi_requirements():
    ex = extract(pair_dense())
    a = get_task(ex, "call0.scalar")
    b = get_task(ex, "call1.scalar")
    assert a.tir == b.tir
    assert "bindings" in space.differences(ex, a.id, b.id)
    packed = get_task(ex, "call0.i8_multi4")
    dot = get_task(ex, "call0.i8_dot4")
    assert {"abi", "instruction", "tir"} <= set(space.differences(ex, packed.id, dot.id))
    independent = space.prepare(ex, seed=13)
    shared = space.prepare(extract(pair_dense(), reuse_proof=PROOF), seed=13)
    assert len(independent.generation.contexts) == 6 and len(shared.generation.contexts) == 3
    assert all(len(c.links) == 2 for c in shared.generation.contexts)
    ex = extract()
    assert {"packing", "bindings"} <= set(
        space.differences(ex, get_task(ex, "call0.i8_dot4").id, get_task(ex, "call2.i8_dot4").id)
    )
    assert "call2.i8_multi4" not in {v.id for v in ex.study.variants}


def test_pointwise_and_tiny_region_filters():
    plan = space.prepare(extract(conv_graph(), numerical=FLOAT), seed=123)
    assert len(plan.generation.contexts) == 2
    tiny = one_dense(1, 1, 4)
    assert not space.prepare(extract(tiny), seed=1).generation.contexts
    explicit = space.prepare(extract(tiny, include_simple_tasks=True), seed=1)
    assert len(explicit.generation.contexts) == 2
    other = space.prepare(extract(dense_graph(handover=True), include_simple_tasks=True), seed=3)
    assert other.generation.excluded[get_task(other, "call2.scalar").id] == "unsupported"
    assert len(other.generation.contexts) == 6


def test_configuration_reproducibility_and_space_identity():
    config = space.Config(row_tiles=[1, 3], unroll=[3], max_schedules=5)
    assert config.row_tiles == (1, 3)
    assert space.Config.from_json(config.to_json()) == config
    ex = extract(one_dense())
    first = space.prepare(ex, config, seed=6)
    again = space.prepare(ex, config, seed=6)
    assert space.Manifest.from_json(first.generation.to_json()) == first.generation
    assert first.generation == again.generation
    assert first.study == again.study
    for other in (
        space.prepare(ex, config, seed=9),
        space.prepare(ex, replace(config, unroll=[]), seed=6),
    ):
        assert first.generation != other.generation
        t1 = get_task(first, "call0.scalar")
        t2 = get_task(other, "call0.scalar")
        assert t1.space != t2.space and t1.digest != t2.digest and t1.id != t2.id
        assert t1.tir == t2.tir
    with pytest.raises(ValueError, match="already"):
        space.prepare(first, seed=9)


@pytest.mark.parametrize(
    "opts",
    [
        dict(row_tiles=[1, 0]),
        dict(row_tiles=[2, 2]),
        dict(row_tiles=[True]),
        dict(orders=["mn", "kn"]),
        dict(rules=[]),
        dict(rules=["tile"]),
        dict(max_schedules=0),
        dict(unroll=[0]),
        dict(version=99),
        dict(mutate_rows=1),
        dict(union="yes"),
    ],
)
def test_invalid_generator_contracts(opts):
    with pytest.raises(ValueError):
        space.Config(**opts)


@pytest.mark.parametrize("seed", [None, 0, -1, True, 2 ** 31])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        space.prepare(extract(one_dense(), target=CPU), seed=seed)


def test_rebinding_requires_the_original_declared_provider(tmp_path):
    ex = extract(one_dense(), target=option_target(tmp_path / "local"))
    a = get_task(ex, "call0.i8_multi4")
    native = ex.tasks[a.id]
    changed = tvm.tir.Schedule(native.dispatched[0])
    block = changed.get_block("flex_packed_dense")
    changed.unannotate(block, "flex.kernel_digest")
    changed.annotate(block, "flex.kernel_digest", "foreign")
    different = ms.ExtractedTask(a.id, native.mod, ex.target, [changed.mod], 1)
    with pytest.raises(ValueError, match="digest|TIR"):
        space.prepare(replace(ex, tasks={**ex.tasks, a.id: different}), seed=1)


def test_partition_shares_only_a_reversible_provider_choice(tmp_path):
    base = extract(one_dense(), target=option_target(tmp_path / "sources"))
    first = get_task(base, "call0.i8_multi4")
    second = get_task(base, "call0.unrolled")
    assert first.tir != second.tir
    assert not space.differences(base, first.id, second.id)
    prepared = space.prepare(base, seed=1)
    group = prepared.generation.for_task(get_task(prepared, "call0.unrolled").id)
    assert len(group.tasks) == 2
    assert group.id == get_task(prepared, "call0.i8_multi4").space
    independent = space.prepare(base, space.Config(union=False), seed=1)
    assert all(len(group.tasks) == 1 for group in independent.generation.contexts)
    with pytest.raises(ValueError, match="context"):
        prepared.generation.for_task(first.id)


def test_context_identity_binds_target_toolchain_and_protocol():
    spaces = []
    for opts in (
        {},
        {"target": CPU.replace("llvm", "c")},
        {"toolchain": "different"},
        {"protocol": "single-repeat"},
    ):
        ex = space.prepare(extract(one_dense(), **opts), seed=4)
        spaces.append(get_task(ex, "call0.scalar").space)
    assert len(set(spaces)) == len(spaces)


def test_same_seed_and_cap_preserve_choices_across_partitions(tmp_path):
    base = extract(one_dense(m=12), target=option_target(tmp_path / "local"))

    def settings(union, limit, label):
        study = space.create(base, space.Config(union=union, max_schedules=limit), seed=49)
        t = get_task(study.extraction, "call0." + label)
        report = study.for_task(t.id).generate()
        return {
            (o.rule, o.order, o.factor, o.unroll)
            for o in report.summary.outcomes
            if o.task == t.id and not o.rejection
        }

    for label in ("i8_multi4", "unrolled"):
        small = settings(True, 5, label)
        assert len(small) == 5
        assert small == settings(False, 5, label)
        assert small < settings(True, 8, label)
