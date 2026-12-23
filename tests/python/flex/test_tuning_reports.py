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

"""Report coverage separately from the cost of the winning complete plan."""

import pytest
import tvm
from tvm import relay, meta_schedule as ms
import numpy as np
from tvm.flex.dispatch import compiler as fc, tuning

from compiler_fixtures import get_task, native, one_dense, pair_dense
from dispatch_fixtures import FLOAT, conv_graph
from planning_fixtures import SCALAR, create, submit_fake, three
from test_dispatch_pointwise import choices


@pytest.mark.parametrize("baseline", ["default", "trivial", "both"])
def test_baselines_are_direct_observations_not_new_attempts(baseline):
    spec = create(target=SCALAR, budget=2, baseline=baseline)
    db = ms.database.MemoryDatabase()
    ex = spec.extraction
    a = fc.observe(
        ex, get_task(ex, "call0.default").id, run_secs=[7e-6], correct=True, launch_ok=True
    )
    b = native(db, ex, get_task(ex, "call0.trivial"), 9)
    report = spec.report(observations=[a, b], database=db)
    assert report.progress.submitted == 0
    assert report.progress.remaining == 2
    assert report.selection.result.estimate.total_us == pytest.approx(
        9 if baseline == "trivial" else 7
    )
    assert set(report.selection.result.controls) == (
        {"default", "trivial"} if baseline == "both" else {baseline}
    )
    assert report == tuning.Report.from_json(report.to_json())
    assert spec.plan.manifest.contexts[0].id in report.render()


def test_exhausted_budget_does_not_invent_complete_coverage():
    spec = create(three(), target=SCALAR, budget=1)
    db = ms.database.MemoryDatabase()
    report = spec.report(submit_fake(spec, spec.start(), db), database=db)
    assert report.selection.result.estimate.known_us == pytest.approx(4)
    assert report.selection.result.estimate.total_us is None
    assert tuple(report.selection.result.estimate.unresolved) == ("call1", "call2")
    assert report.progress.remaining == 0
    assert len(report.coverage) == 3
    assert sum(c.completed for c in report.coverage.values()) == 1
    assert "incomplete" in report.render() and "call2" in report.render()


def test_keeps_tiny_step_of_whole_alternative_and_filters_unsupported_tasks():
    x = relay.var("x", shape=(1, 4), dtype="int8")
    outputs = [
        relay.nn.dense(x, relay.const(np.ones((n, 4), dtype="int8")), out_dtype="int32")
        for n in (1, 32)
    ]
    mod = tvm.IRModule.from_expr(relay.Tuple(outputs))
    g = fc.Group(
        "both", ("call0", "call1"), (fc.Alternative("scalar", (fc.Implementation(),) * 2),)
    )
    spec = create(mod, target=SCALAR, groups=[g], budget=2)
    assert len({c.task for c in spec.plan.initial}) == 2
    db = ms.database.MemoryDatabase()
    half = submit_fake(spec, spec.start(), db)
    assert spec.report(half, database=db).selection.result.estimate.total_us is None
    complete = submit_fake(spec, half, db)
    assert spec.report(complete, database=db).selection.result.estimate.total_us == pytest.approx(8)
    tiny = create(one_dense(1, 1, 4), target=SCALAR)
    assert not tiny.plan.candidates
    assert "simple" in tiny.report().render()


@pytest.mark.parametrize("price,winner,total", [(0.5, "chain.YX", 7), (2, "chain.XX", 9)])
def test_conversion_prices_change_the_complete_winner_only(price, winner, total):
    mod = conv_graph()
    groups = choices(mod, ("XX", "YX"), kernels={("YX", 0): "f32_dot4"})
    spec = create(mod, budget=3, groups=groups, conversion_us=price, numerical=FLOAT)
    ex = spec.extraction
    db = ms.database.MemoryDatabase()
    ledger = spec.start()
    prices = {
        get_task(ex, "chain.XX", 0).id: 5,
        get_task(ex, "chain.YX", 0).id: 2,
        get_task(ex, "chain.YX", 1).id: 4,
    }
    assert len(set(c.task for c in spec.plan.initial)) == 3
    for proposal in spec.plan.initial:
        ledger = submit_fake(spec, ledger, db, cost=prices[proposal.task])
    report = spec.report(ledger, database=db)
    assert report.selection.result.regions[0].winner == winner
    assert report.selection.result.estimate.total_us == pytest.approx(total)
    assert "conversion" in report.render() and "chain.YX" in report.render()
