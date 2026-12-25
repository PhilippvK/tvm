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

"""An isolated default LLVM MetaSchedule optimizer for one physical NT dense task."""

from contextlib import contextmanager
import math
import random

import numpy as np
import tvm
from tvm import meta_schedule as ms

from .evolution import BATCH, WARMUP, population_limit, streams


class Native:
    """Generate an ordered population, then learn from its checked subset.

    Each instance has its own TuneContext, XGBModel, memory database and RNG state.
    The persisted native database belongs to the measured session. It is never
    passed to the optimizer, even for an interrupted session.
    """

    def __init__(self, planner, stream):
        if stream not in streams(planner):
            raise ValueError("foreign LLVM search stream")
        order = tvm.get_global_func(
            "meta_schedule.SearchStrategyEvolutionarySearchMutatorOrder", allow_missing=True
        )
        if order is None:
            raise ValueError("LLVM search needs the native ordered sampler. Rebuild TVM.")
        self._numpy = np.random.RandomState(stream.seed).get_state()
        self._python = random.Random(stream.seed).getstate()
        self.pending = None
        self.exhausted = False
        with self._rng():
            from tvm.meta_schedule.cost_model.xgb_model import XGBConfig

            ex = planner.extraction
            self.ctx = ms.TuneContext(
                mod=ex.tasks[stream.task].dispatched[0],
                target=ex.target,
                task_name=stream.context,
                num_threads=1,
                rand_state=stream.seed,
                space_generator=ms.space_generator.PostOrderApply(
                    sch_rules="llvm", postprocs="llvm", mutator_probs="llvm"
                ),
                search_strategy=ms.search_strategy.EvolutionarySearch(),
            )
            masses = self.ctx.space_generator.mutator_probs
            self.weights = tuple(float(masses[m]) for m in order(self.ctx.search_strategy))
            if not self.weights or self.weights != tuple(sorted(self.weights, reverse=True)):
                raise ValueError("unexpected native mutator order")
            self.model = ms.cost_model.XGBModel(
                config=XGBConfig(seed=stream.seed, nthread=1), num_warmup_samples=WARMUP
            )
            self.db = ms.database.MemoryDatabase()
            self.workload = self.db.commit_workload(self.ctx.mod)
            # Bound proposal generation independently of the global paid budget.
            # The scheduler will never spend a slot on a rejected proposal.
            self.limit = population_limit(planner.plan.budget)
            self.asked = 0
            self.ctx.pre_tuning(
                self.limit * BATCH,
                num_trials_per_iter=BATCH,
                design_spaces=self.ctx.generate_design_space(),
                database=self.db,
                cost_model=self.model,
            )

    @contextmanager
    def _rng(self):
        # The v0.18 XGB warm-up predictor uses module-level np.random.
        # All FLEX host asks and updates are serial on the scheduler thread.
        numpy, python = np.random.get_state(), random.getstate()
        try:
            np.random.set_state(self._numpy)
            random.setstate(self._python)
            yield
        finally:
            self._numpy, self._python = np.random.get_state(), random.getstate()
            np.random.set_state(numpy)
            random.setstate(python)

    @property
    def trained(self):
        return self.model.data_size

    @property
    def learned(self):
        return self.trained >= WARMUP and self.model.booster is not None

    def ask(self):
        if self.pending is not None:
            raise ValueError("notify the pending LLVM batch first")
        if self.exhausted or self.asked >= self.limit:
            self.exhausted = True
            return ()
        with self._rng():
            candidates = tuple(self.ctx.generate_measure_candidates() or ())
        self.asked += 1
        if candidates:
            self.pending = candidates
        else:
            self.exhausted = True
        return candidates

    def tell(self, samples):
        """Notify the full proposal batch. Only verified observations enter XGBoost."""
        if self.pending is None or any(
            type(i) is not int or i < 0 or i >= len(self.pending) for i in samples
        ):
            raise ValueError("unexpected LLVM feedback indices")
        if any(
            not seconds
            or any(type(s) not in (int, float) or not math.isfinite(s) or s <= 0 for s in seconds)
            for seconds in samples.values()
        ):
            raise ValueError("expected finite positive samples")
        results, checked, training = [], [], []
        with self._rng():
            for i, candidate in enumerate(self.pending):
                if i not in samples:
                    results.append(ms.runner.RunnerResult(None, "no verified measurement"))
                    continue
                seconds = list(map(float, samples[i]))
                result = ms.runner.RunnerResult(seconds, None)
                record = ms.database.TuningRecord(
                    candidate.sch.trace,
                    self.workload,
                    seconds,
                    self.ctx.target,
                    candidate.args_info,
                )
                self.db.commit_tuning_record(record)
                checked.append(candidate)
                training.append(result)
                results.append(result)
            self.ctx.notify_runner_results(list(self.pending), results)
            if checked:
                self.model.update(self.ctx, checked, training)
        self.pending = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with self._rng():
            self.ctx.post_tuning()
