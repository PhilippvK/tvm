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

"""Create native contexts, inspect bounded samples and retain every branch outcome."""

from dataclasses import dataclass
from typing import Optional, Tuple

import tvm
from tvm import meta_schedule as ms, tir

from ..._schema import _Node
from ...target import resolve
from ..compiler.extraction import Extraction, _tir_digest
from ..model import _Document, _digest, VERSION
from .blocks import dense_owners
from .model import Config, Group, check_options
from .native import tune_context
from .partition import prepare
from .postproc import finish
from .rules import Choice, Recipe, Program, TAG, decision, program


@dataclass(frozen=True)
class Outcome(_Node):
    task: str
    rule: str
    order: str
    factor: Optional[int]
    unroll: bool
    digest: Optional[str] = None
    duplicate_of: Optional[int] = None
    rejection: Optional[str] = None


@dataclass(frozen=True)
class Summary(_Document):
    context: str
    outcomes: Tuple[Outcome, ...]
    version: int = VERSION


@dataclass(frozen=True)
class Candidate:
    """An unmeasured, fully postprocessed module and its original trace."""

    task: str
    rule: str
    digest: str
    trace: tir.schedule.Trace
    mod: tvm.IRModule


@dataclass(frozen=True)
class Report:
    summary: Summary
    candidates: Tuple[Candidate, ...]

    @property
    def duplicates(self):
        return tuple(row for row in self.summary.outcomes if row.duplicate_of is not None)

    @property
    def rejected(self):
        return tuple(row for row in self.summary.outcomes if row.rejection is not None)


@dataclass(frozen=True)
class Context:
    """All compatible native branches and their original call-to-variant links."""

    descriptor: Group
    context: ms.TuneContext
    _policy: Program

    @property
    def id(self):
        return self.descriptor.id

    @property
    def tasks(self):
        return self.descriptor.tasks

    @property
    def links(self):
        return self.descriptor.links

    def diagnose(self, sch):
        """Return the postprocessing failure without changing the caller's schedule."""
        try:
            finish(self._policy, sch.copy())
        except (ValueError, TypeError, tvm.error.TVMError) as err:
            return str(err)
        return None

    def generate(self):
        """Apply the shared postprocessor. Never build, tune or run a workload."""
        report = self.process(self.context.generate_design_space())
        missing = []
        for choice in self._policy.choices:
            for rule in self._policy.config.finite_rules:
                if not any(r.rule == rule for r, _ in self._policy.prefixes(choice)):
                    reason = "per-task schedule limit"
                    if rule == "tiled" and not self._policy.factors(
                        Recipe(self.id, choice.task, rule, self._policy.config.orders[0], False)
                    ):
                        reason = "no exact row tile for all owners"
                    missing.append(Outcome(choice.task, rule, "", None, False, rejection=reason))
        summary = Summary(self.id, report.summary.outcomes + tuple(missing))
        return Report(summary, report.candidates)

    def process(self, schedules):
        """Classify a finite list of serial prefixes, including near misses and duplicates."""
        rows = []
        candidates = []
        seen = {}
        postproc = self.context.space_generator.postprocs[0]
        for original in schedules:
            sch = original.copy()
            sch.enter_postproc()
            recipe = None
            factor = None
            try:
                raw = next(
                    str(inst.inputs[1])
                    for inst in sch.trace.insts
                    if inst.kind.name == "Annotate" and str(inst.attrs[0]) == TAG
                )
                recipe = Recipe.from_json(raw)
                factor = decision(self._policy, recipe, sch.trace)
                if not postproc.apply(sch):
                    raise ValueError(self.diagnose(sch) or "postprocessing rejected the schedule")
            except (StopIteration, ValueError, TypeError, tvm.error.TVMError) as err:
                rows.append(
                    Outcome(
                        recipe.task if recipe else "",
                        recipe.rule if recipe else "",
                        recipe.order if recipe else "",
                        factor,
                        recipe.unroll if recipe else False,
                        rejection=str(err) or "missing generator owner",
                    )
                )
                continue
            digest = _tir_digest(sch.mod)
            key = recipe.task, digest
            duplicate = None
            if key in seen:
                duplicate, other = seen[key]
                if not tvm.ir.structural_equal(other, sch.mod):
                    raise ValueError("scheduled TIR digest collision")
            else:
                seen[key] = (len(rows), sch.mod)
                candidates.append(Candidate(recipe.task, recipe.rule, digest, sch.trace, sch.mod))
            rows.append(
                Outcome(
                    recipe.task, recipe.rule, recipe.order, factor, recipe.unroll, digest, duplicate
                )
            )
        return Report(Summary(self.id, rows), tuple(candidates))


@dataclass(frozen=True)
class Spaces:
    extraction: Extraction
    contexts: Tuple[Context, ...]

    @property
    def manifest(self):
        return self.extraction.generation

    def for_task(self, task):
        """Select by prepared task identity, independent of generator ordering."""
        group = self.manifest.for_task(task)
        return next(c for c in self.contexts if c.id == group.id)


def create(extraction, config=Config(), *, seed):
    """Prepare a fresh opt-in extraction and create one serial context per compatible group."""
    ex = prepare(extraction, config, seed=seed)
    contexts = []
    for group in ex.generation.contexts:
        policy = program(ex, group)
        contexts.append(Context(group, tune_context(policy, ex.target), policy))
    return Spaces(ex, tuple(contexts))


def prim_func_context(func, target, config=Config(), *, seed, runtime=None):
    """Return a native context for independent FLEX dense blocks in one PrimFunc.

    This lower-level route exercises the same mutation and postprocessing policy
    on a whole TIR function. Only a Relay extraction owns source links and costs.
    """
    check_options(config, seed)
    if not isinstance(func, tir.PrimFunc):
        raise ValueError("expected a TIR PrimFunc")
    target = target if isinstance(target, tvm.target.Target) else tvm.target.Target(target)
    state = resolve(target, runtime=runtime)
    mod = tvm.IRModule({"main": func})
    owners = dense_owners(mod, state)
    identity = "flex." + _digest("space.prim_func", (_tir_digest(mod), state, config, seed))
    program_spec = Program(identity, config, seed, state, mod, (Choice(identity, owners),))
    return tune_context(program_spec, target)
