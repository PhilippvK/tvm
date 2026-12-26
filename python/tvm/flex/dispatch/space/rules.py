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

"""Bounded serial prefixes with explicit, replayable choices for each contraction."""

from dataclasses import dataclass
from functools import cached_property
from itertools import zip_longest
from types import MappingProxyType
from typing import Tuple

import tvm
from tvm import tir

from ...target.binding import Resolution
from ..model import _Document, _digest, VERSION
from .blocks import Owner, rebind, owner
from .model import Config


TAG = "flex.generator"


@dataclass(frozen=True)
class Recipe(_Document):
    """Branch identity survives sampling. Row factors are native trace decisions."""

    context: str
    task: str
    rule: str
    order: str
    unroll: bool
    version: int = VERSION


@dataclass(frozen=True)
class Choice:
    task: str
    owners: Tuple[Owner, ...]
    fused: bool = False


@dataclass(frozen=True)
class Program:
    """Immutable context shared by the child generators, mutation and postprocessing."""

    id: str
    config: Config
    seed: int
    state: Resolution
    mod: tvm.IRModule
    choices: Tuple[Choice, ...]

    def choice(self, name):
        for item in self.choices:
            if item.task == name:
                return item
        raise ValueError(f"{name} is not a member of this context")

    def factors(self, recipe):
        blocks = self.choice(recipe.task).owners
        return tuple(
            n
            for n in self.config.row_tiles
            if all(b.rows % n == 0 for b in blocks)
            and (not recipe.unroll or n in self.config.unroll)
        )

    @cached_property
    def _items(self):
        return MappingProxyType({c.task: self._prefixes(c) for c in self.choices})

    def prefixes(self, choice):
        return self._items[choice.task]

    def rules_for(self, choice):
        """Only expose the local epilogue schedule for a validated fused reduction."""
        return tuple(r for r in self.config.finite_rules if choice.fused or r != "fused_local")

    def _prefixes(self, choice):
        """Share a per-task limit fairly across rules. The seed orders exact divisors."""
        rules = []
        for rule in self.rules_for(choice):
            items = []
            for order in self.config.orders[:1] if rule == "fused_local" else self.config.orders:
                recipe = Recipe(self.id, choice.task, rule, order, False)
                if rule in ("serial", "fused_local"):
                    items.append((recipe, None))
                else:
                    for factor in self.factors(recipe):
                        items.append((recipe, factor))
                        if factor in self.config.unroll:
                            items.append((Recipe(self.id, choice.task, rule, order, True), factor))
            # Equal seeds allocate the same choices across compatible providers, even
            # when a comparison changes the partition, task ID or per-task limit.
            def order_key(pair):
                recipe, factor = pair
                return _digest(
                    "space.order", (self.seed, recipe.rule, recipe.order, recipe.unroll, factor)
                )

            items.sort(key=order_key)
            rules.append(items)
        return tuple(pair for row in zip_longest(*rules) for pair in row if pair is not None)[
            : self.config.max_schedules
        ]

    def valid(self, recipe, factor):
        if (
            recipe.context != self.id
            or recipe.rule not in self.config.finite_rules
            or recipe.order not in self.config.orders
        ):
            return False
        choice = self.choice(recipe.task)
        if not self.config.mutate_rows:
            return (recipe, factor) in self.prefixes(choice)
        if not any(spec == recipe for spec, _ in self.prefixes(choice)):
            return False
        if recipe.rule in ("serial", "fused_local"):
            return factor is None and not recipe.unroll
        return factor in self.factors(recipe)


def program(ex, group):
    tasks = {t.id: t for t in ex.study.tasks}
    choices = tuple(
        Choice(name, (owner(ex, tasks[name]),), "fusion" in tasks[name].options)
        for name in group.tasks
    )
    return Program(
        group.id,
        ex.generation.config,
        ex.generation.seed,
        ex.assessment.resolution,
        ex.tasks[group.tasks[0]].dispatched[0],
        choices,
    )


def prefix(policy, recipe, factor, mod=None):
    """Apply only spatial choices. The owning postprocessor handles the fixed inner tile."""
    if not policy.valid(recipe, factor):
        raise ValueError("invalid serial rule, order or tile")
    schedule = tir.Schedule(policy.mod if mod is None else mod, seed=policy.seed, debug_mask="all")
    for block in policy.choice(recipe.task).owners:
        rv = schedule.get_block(block.name)
        if block.kernel and len(policy.choices) > 1:
            rebind(schedule, rv, block.kernel)
        schedule.annotate(rv, TAG, recipe.to_json())
        if recipe.rule == "fused_local":
            continue
        loops = schedule.get_loops(rv)
        row = loops[block.row_axis]
        col = loops[block.col_axis]
        # Reorder intact axes so both parts of the row stay adjacent after splitting.
        if (block.row_axis < block.col_axis) != (recipe.order == "mn"):
            schedule.reorder(*((row, col) if recipe.order == "mn" else (col, row)))
        if factor is not None:
            factors = schedule.sample_perfect_tile(
                row,
                n=2,
                max_innermost_factor=max(policy.config.row_tiles),
                decision=[block.rows // factor, factor],
            )
            _, inner = schedule.split(row, factors=factors)
            if recipe.unroll:
                schedule.unroll(inner)
    return schedule


def decision(policy, recipe, trace):
    """Validate all row decisions, including mutations, before calling Tensorize."""
    samples = [inst for inst in trace.insts if inst.kind.name == "SamplePerfectTile"]
    owners = policy.choice(recipe.task).owners
    if recipe.rule in ("serial", "fused_local"):
        if samples:
            raise ValueError("extra tile decision")
        return None
    if len(samples) != len(owners):
        raise ValueError("missing row decision")
    result = None
    for block, inst in zip(owners, samples):
        if inst not in trace.decisions:
            raise ValueError("missing row decision")
        outer, inner = map(int, trace.decisions[inst])
        if outer * inner != block.rows or inner not in policy.factors(recipe):
            raise ValueError("invalid row decision")
        if result is not None and result != inner:
            raise ValueError("inconsistent row decisions")
        result = inner
    return result
