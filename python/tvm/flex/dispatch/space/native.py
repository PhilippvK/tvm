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

"""Native MetaSchedule adapters. Child generators have no implicit target defaults."""

import tvm
from tvm import meta_schedule as ms
from tvm.meta_schedule.mutator import PyMutator
from tvm.meta_schedule.space_generator import PySpaceGenerator, SpaceGeneratorUnion
from tvm.meta_schedule.utils import derived_object

from .postproc import SerialPostproc
from .rules import Recipe, TAG, decision, prefix


@derived_object
class MutateRows(PyMutator):
    """Cycle over exact legal spatial factors and discard obsolete postprocessing."""

    def __init__(self, policy):
        self.policy = policy

    def _initialize_with_tune_context(self, context):
        if context.task_name != self.policy.id:
            raise ValueError("foreign FLEX mutation context")

    def apply(self, trace, _):
        tags = {
            str(inst.inputs[1])
            for inst in trace.insts
            if inst.kind.name == "Annotate" and str(inst.attrs[0]) == TAG
        }
        if len(tags) != 1:
            return None
        try:
            recipe = Recipe.from_json(tags.pop())
            factor = decision(self.policy, recipe, trace)
            if factor is None or not self.policy.valid(recipe, factor):
                return None
            factors = self.policy.factors(recipe)
            if len(factors) < 2:
                return None
            new = factors[(factors.index(factor) + 1) % len(factors)]
            samples = [op for op in trace.insts if op.kind.name == "SamplePerfectTile"]
            for block, sample in zip(self.policy.choice(recipe.task).owners, samples):
                trace = trace.with_decision(sample, [block.rows // new, new], remove_postproc=True)
            return trace
        except (ValueError, TypeError, tvm.error.TVMError):
            return None

    def clone(self):
        return MutateRows(self.policy)


def _shared(policy):
    mutate = policy.config.mutate_rows and "tiled" in policy.config.finite_rules
    return [SerialPostproc(policy)], {MutateRows(policy): 1.0} if mutate else {}


@derived_object
class SerialGenerator(PySpaceGenerator):
    """Emit the assigned branch directly, with no inherited parallel or layout rules."""

    def __init__(self, policy, items, *, standalone=False):
        self.policy = policy
        self.items = items
        self.standalone = standalone
        self.sch_rules = []
        self.postprocs, self.mutator_probs = _shared(policy) if standalone else ([], {})

    def _initialize_with_tune_context(self, context):
        if context.task_name != self.policy.id:
            raise ValueError("foreign FLEX generator context")

    def generate_design_space(self, mod):
        if not tvm.ir.structural_equal(self.policy.mod, mod):
            raise ValueError("FLEX space requires its original input module")
        return [prefix(self.policy, recipe, factor, mod) for recipe, factor in self.items]

    def clone(self):
        return SerialGenerator(self.policy, self.items, standalone=self.standalone)


def tune_context(policy, target):
    """One generator per provider and rule. Only the union owns the shared policy."""
    items = tuple(pair for choice in policy.choices for pair in policy.prefixes(choice))
    if policy.config.union and len(items) > 0:
        children = []
        for choice in policy.choices:
            for rule in policy.config.finite_rules:
                selected = tuple(
                    pair for pair in items if pair[0].task == choice.task and pair[0].rule == rule
                )
                if selected:
                    children.append(SerialGenerator(policy, selected))
        postprocs, probs = _shared(policy)
        generator = SpaceGeneratorUnion(
            children, sch_rules=[], postprocs=postprocs, mutator_probs=probs
        )
    else:
        generator = SerialGenerator(policy, items, standalone=True)
    return ms.TuneContext(
        mod=policy.mod,
        target=target,
        space_generator=generator,
        task_name=policy.id,
        rand_state=policy.seed,
        num_threads=1,
    )
