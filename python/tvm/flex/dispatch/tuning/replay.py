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

"""Validated lowering from portable reports, without constructing tuning contexts."""

from .. import compiler as fc, space
from ..model import _digest
from .ledger import Accounting
from .report import describe, graph_estimate


def replay(base, report, *, database=None, expected_manifest=None, mod_name="default"):
    """Build the complete selection after independent accounting and compiler checks."""
    plan = report.plan
    saved = plan.manifest
    if plan.search:
        from .adaptive import project
        from .planner import create

        initial = create(
            base,
            budget=plan.budget,
            seed=saved.seed,
            config=saved.config,
            baseline=plan.baseline,
            conversion_us=plan.prices.conversions if plan.prices else None,
            switch_us=plan.prices.switches if plan.prices else None,
            workspace_bytes=plan.prices.workspace_bytes if plan.prices else None,
        )
        ex = project(initial, report).extraction
    else:
        from .planner import price_columns

        ex = space.prepare(price_columns(base, plan.prices), saved.config, seed=saved.seed)
    if saved != ex.generation or plan.study_digest != _digest("budget.study", ex.study):
        raise ValueError("stale source, target or generator policy")
    allocation = Accounting(plan)
    pending = allocation.pending(report.ledger)
    selection = report.selection
    graph = None
    route = None
    if ex.independent != (plan.prices is not None):
        raise ValueError("inconsistent graph pricing policy")
    if ex.independent:
        from ..compiler.history import _resolve

        verified, programs = _resolve(ex, selection.observations, database, plan.baseline)
        if verified != selection:
            raise ValueError("stale graph evidence")
        graph, route = graph_estimate(ex, verified, programs, plan.prices)
        if route is None:
            raise ValueError(graph.headline())
    if (
        selection.result.baseline != plan.baseline
        or describe(plan, report.ledger, selection, pending, graph=graph) != report
    ):
        raise ValueError("inconsistent saved accounting")
    observations = {o.id: o for o in selection.observations}
    for item in report.ledger.attempts:
        if observations.get(item.id) != item.observation:
            raise ValueError("inconsistent paid evidence")
        if (
            item.observation
            and selection.scheduled.get(item.id) != allocation._index[item.candidate].digest
        ):
            raise ValueError("inconsistent scheduled candidate")
    # fc.build revalidates the native traces on the exact branch and audits
    # every generated call and argument, including conversion invocations.
    factory = fc.build(ex, route or selection, database=database, mod_name=mod_name)
    if expected_manifest is not None and factory.flex_manifest != expected_manifest:
        raise ValueError("compiled executor manifest differs from saved evidence")
    return factory
