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

"""An unmeasured graph is a compiler input, never a successful tuning observation."""

from dataclasses import replace

import numpy as np
import pytest
from tvm.flex.dispatch import space

from compiler_fixtures import extract, fc
from qnn_fixtures import COVER, convolution_columns, dense_chain, execute, matrix


def catalog(base, seed=3):
    return space.GraphCandidates(
        base, config=space.Config(rules=("serial", "fused_local"), orders=("mn",)), seed=seed
    )


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_unmeasured_graph_includes_only_its_generated_choices(kind):
    mod, x, expected = dense_chain()
    book = catalog(matrix(mod, kind))
    assert len(book.reports) == len(book.extraction.search_tasks)
    for name in ("graph.default", "graph.trivial"):
        graph = book.plan(book.column(name))
        factory = book.build(graph)
        assert len(factory.flex_manifest.invocations) == 3
        assert all(
            row.candidate is None and row.record is None
            for row in factory.flex_manifest.invocations
        )
        np.testing.assert_array_equal(execute(factory, x=x)[0], expected)
    original = book.plan(book.column("graph.option3"))
    local = book.plan(book.column("graph.option3", fused="fused_local"))
    assert original.id != local.id and local.peak_bytes == expected.nbytes + 4
    assert original.peak_bytes > local.peak_bytes
    (pick,) = local.steps
    assert pick.calls == COVER and pick.rule == "fused_local"
    assert book.program(pick).trace is not None
    rebuilt = book.build(space.GraphCandidate.from_json(local.to_json()))
    (row,) = rebuilt.flex_manifest.invocations
    assert row.covered == COVER and row.record is None and row.candidate == pick.id
    assert fc.Manifest.from_json(rebuilt.flex_manifest.to_json()) == rebuilt.flex_manifest
    with pytest.raises(ValueError, match="candidate"):
        replace(row, record="not-observed")
    np.testing.assert_array_equal(execute(rebuilt, x=x)[0], expected)
    # The same code may come from two separate cold extractions.
    second = catalog(matrix(mod, kind))
    assert second.build(local).flex_manifest == rebuilt.flex_manifest


def test_comparison_across_columns_accounts_for_required_views():
    ex, x, (ref,) = convolution_columns()
    book = catalog(ex)
    fused = book.column("graph.option2", fused="fused_local")[0]
    split = book.column("graph.base")
    graph = book.plan((fused, split[-1]))
    assert graph.copies == {"call2.0:NCHW->NHWC": 210}
    factory = book.build(graph)
    assert sum(i.call is None for i in factory.flex_manifest.invocations) == 1
    np.testing.assert_array_equal(execute(factory, x=x)[0], ref)
    paired = book.plan((fused, book.column("graph.option1")[-1]))
    assert not paired.copies
    assert len(book.build(paired).flex_manifest.invocations) == 2
    for invalid in [(fused,), (fused, *split[1:]), tuple(reversed(split)), ()]:
        with pytest.raises(ValueError, match="coverage"):
            book.plan(invalid)
    with pytest.raises(ValueError, match="control"):
        book.plan((fused, book.column("graph.default")[-1]))


def test_unmeasured_replay_checks_identity_and_storage():
    mod = dense_chain()[0]
    base = matrix(mod)
    book = catalog(base)
    steps = book.column("graph.option2")
    plan = book.plan(steps)
    for bad in (
        replace(plan, design="old"),
        replace(plan, peak_bytes=3),
        replace(plan, copies={"x": 4}),
    ):
        with pytest.raises(ValueError, match="stale"):
            book.build(bad)
    (pick,) = steps
    with pytest.raises(ValueError, match="candidate"):
        book.plan([replace(pick, program="other")])
    with pytest.raises(ValueError, match="candidate|stale"):
        catalog(base, seed=5).build(plan)
    with pytest.raises(ValueError, match="candidate|stale"):
        catalog(matrix(mod, config={})).build(plan)
    with pytest.raises(ValueError, match="candidate|stale"):
        catalog(matrix(dense_chain(bias_value=2)[0])).build(plan)
    with pytest.raises(ValueError, match="per_call"):
        catalog(extract(mod))
    with pytest.raises(ValueError, match="fused"):
        book.column("graph.option2", fused="unknown")


def test_unmeasured_preparation_refuses_mismatched_program():
    book = catalog(matrix(dense_chain()[0]))
    plan = book.plan(book.column("graph.option3"))
    item = book.program(plan.steps[0])
    item.mod.update_func(item.mod.get_global_var("main"), item.mod["main"].with_attr("changed", 1))
    with pytest.raises(ValueError, match="changed"):
        book.build(plan)
