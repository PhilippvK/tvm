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

"""Run an admitted serial FLEX queue through the native MetaSchedule scheduler."""

from collections import defaultdict

import numpy as np
import tvm
from tvm import meta_schedule as ms

from .live import Binding


@ms.derived_object
class _Serial(ms.task_scheduler.PyTaskScheduler):
    """Join before allocating another trial, including switches between contexts."""

    def __init__(self, order):
        self.order = iter(order)
        self.previous = None

    def next_task_id(self):
        if self.previous is not None:
            self.join_running_task(self.previous)
        self.previous = next(self.order, -1)
        return self.previous


@ms.derived_object
class _Queue(ms.search_strategy.PySearchStrategy):
    """The planner has already made the random decisions and run postprocessors."""

    def __init__(self, source=None):
        self.source = source

    def _initialize_with_tune_context(self, context):
        self.mod = context.mod
        self.args = ms.arg_info.ArgInfo.from_prim_func(context.mod["main"])

    def pre_tuning(self, max_trials, num_trials_per_iter, design_spaces, database, cost_model):
        self.queue = iter(enumerate(design_spaces))

    def mask_design_spaces(self, mask):
        raise ValueError("the planner already fixed the candidate queue")

    def generate_measure_candidates(self):
        if self.source is not None:
            sch = _replay(self.mod, self.source())
            return [ms.search_strategy.MeasureCandidate(sch, self.args, 0)]
        item = next(self.queue, None)
        if item is None:
            return None
        index, sch = item
        return [ms.search_strategy.MeasureCandidate(sch, self.args, index)]

    def notify_runner_results(self, measure_candidates, results):
        if len(measure_candidates) != 1 or len(results) != 1:
            raise ValueError("expected one result for a serial FLEX proposal")

    def post_tuning(self):
        self.queue = None

    def clone(self):
        return _Queue(self.source)


def _replay(mod, candidate):
    sch = tvm.tir.Schedule(mod)
    candidate.trace.apply_to_schedule(sch, remove_postproc=False)
    if not tvm.ir.structural_equal(sch.mod, candidate.mod):
        raise ValueError("replayed FLEX proposal differs from its admitted schedule")
    return sch


def _space(candidates):
    def generate(base):
        return [_replay(base.mod, c) for c in candidates] if candidates else [base]

    return ms.space_generator.ScheduleFn(generate, sch_rules=[], postprocs=[], mutator_probs={})


def _contexts(planner, proposals, source=None):
    groups = defaultdict(list)
    for proposal in proposals:
        groups[proposal.context].append(planner.candidates[proposal.id])
    contexts, bindings, weights = [], [], []
    ids = {key: i for i, key in enumerate(groups)}
    ex = planner.extraction
    for key, candidates in groups.items():
        group = planner.spaces.for_task(candidates[0].task)
        names = tuple(dict.fromkeys(c.task for c in candidates))
        if group.id != key or not set(names) <= set(group.tasks):
            raise ValueError("proposal does not belong to this tuning context")
        binding = Binding(key, names)
        bindings.append(binding)
        # Native weights count source sites. Only the selector prices multiplicities.
        weights.append(
            len({call for link in ex.links if link.task in names for call in link.calls})
        )
        contexts.append(
            ms.TuneContext(
                mod=group.context.mod,
                target=ex.target,
                task_name=binding.name,
                rand_state=planner.plan.manifest.seed,
                num_threads=1,
                space_generator=_space(candidates if source is None else ()),
                search_strategy=_Queue(source),
            )
        )
    return contexts, weights, bindings, [ids[p.context] for p in proposals]


def tune(
    planner,
    proposals,
    *,
    work_dir,
    database,
    builder,
    runner,
    callback,
    latest,
    console=None,
    adaptive=None,
    limit=None,
):
    """Drive the exact pending prefix, sharing a ledger across all native contexts."""
    from .display import Display

    # The outer scheduler owns the single paid budget and all worker calls.
    # An adaptive producer may ask again only after _Serial joins the last task.
    current = None
    issued = 0

    def stream():
        nonlocal current, issued
        ids = {binding.name: index for index, binding in enumerate(bindings)}
        for proposal, candidate in adaptive:
            current = candidate
            issued += 1
            yield ids[proposal.context]

    if adaptive is not None and not limit:
        # A controls-only run has no native session or scheduler statistics.
        proposals = ()
    tasks, weights, bindings, order = _contexts(
        planner, proposals, None if adaptive is None else lambda: current
    )
    if adaptive is not None:
        order = stream()
    else:
        limit = issued = len(proposals)
    with Display(bindings, latest, directory=work_dir, console=console) as display:
        if not tasks or not limit:
            display.update([])
            return
        scheduler = _Serial(order)
        display.attach(scheduler)
        # This version's RandomModel constructor seeds NumPy's global generator.
        # The finite strategy never queries it. Keep the caller's RNG unchanged.
        state = np.random.get_state()
        try:
            model = ms.cost_model.RandomModel(seed=planner.plan.manifest.seed)
        finally:
            np.random.set_state(state)
        ms.tune_tasks(
            tasks=tasks,
            task_weights=weights,
            work_dir=str(work_dir),
            max_trials_global=limit,
            num_trials_per_iter=1,
            builder=builder,
            runner=runner,
            database=database,
            cost_model=model,
            measure_callbacks=[callback],
            task_scheduler=scheduler,
        )
        if display.snapshot is None or sum(s.trials for s in display.snapshot.scheduler) != issued:
            raise RuntimeError("native scheduler and submitted trial counts disagree")
