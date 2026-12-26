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

"""Exercise bounded native MS generation and one-count reporting for QNN alternatives."""

import numpy as np
import pytest
from tvm import meta_schedule as ms
from tvm.flex.dispatch import space

from compiler_fixtures import fc, get_task
from qnn_fixtures import convolution_columns, dense_chain, execute, matrix
from space_fixtures import observation


@pytest.mark.parametrize("conv", [False, True])
def test_serial_spaces_keep_split_steps_and_fused_reductions(conv):
    base = convolution_columns()[0] if conv else matrix(dense_chain()[0])
    config = space.Config(rules=("serial",), orders=("mn",))
    spaces = space.create(base, config, seed=8)
    ex = spaces.extraction
    assert len(ex.search_tasks) == len(base.search_tasks)
    for task in ex.search_tasks:
        report = spaces.for_task(task).generate()
        assert any(c.task == task for c in report.candidates)
    if conv:
        changed = get_task(ex, "graph.option1", 1)
        original = get_task(ex, "graph.base", 1)
        assert "activation" in space.differences(ex, changed.id, original.id)
        assert "activation" in space.differences(ex, original.id, changed.id)


def test_fused_rule_and_replay_through_tune_context():
    base, x, (ref,) = convolution_columns()
    config = space.Config(rules=("serial", "fused_local"), orders=("mn",))
    spaces = space.create(base, config, seed=5)
    ex = spaces.extraction
    db = ms.database.MemoryDatabase()
    anchor = get_task(ex, "graph.option2")
    depthwise = get_task(ex, "graph.option2", 1)
    records = []
    for task in (anchor, depthwise):
        report = spaces.for_task(task.id).generate()
        assert not [r for r in report.summary.outcomes if r.rejection]
        choices = {c.rule: c for c in report.candidates}
        assert ("fused_local" in choices) == (task == anchor)
        for rule, candidate in choices.items():
            records.append(observation(db, spaces, candidate, 1 if rule == "fused_local" else 3))
    pick = fc.select_graph(ex, records, database=db)
    assert pick.total_us == 4 and pick.calls["call0"].temporary_bytes == 4
    built = fc.build(ex, pick, database=db)
    np.testing.assert_array_equal(execute(built, x=x)[0], ref)


def test_compact_rule_only_excludes_non_fused_tasks():
    ex = matrix(dense_chain()[0])
    spaces = space.create(ex, space.Config(rules=("fused_local",)), seed=9)
    prepared = spaces.extraction
    assert len(prepared.search_tasks) == 2
    for name in prepared.search_tasks:
        (candidate,) = spaces.for_task(name).generate().candidates
        assert candidate.rule == "fused_local"


def test_serial_task_owner_preserves_ordinary_filter():
    from compiler_fixtures import extract
    from qnn_fixtures import host
    from spatial_fixtures import sample

    base = extract(sample(groups=4, split=True, zero=-1)[0], target=host())
    assert not space.prepare(base, seed=5).search_tasks
