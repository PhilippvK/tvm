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

"""Native tensorization and checked replay for a closed signed residual join."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from typing import Optional

import tvm
from tvm import meta_schedule as ms, tir

from ...intrin import ResidualKernel
from ...intrin.match import residual_checks
from ..model import _digest
from .crt_lower import lower
from .extraction import _tir_digest
from .native_records import FiniteRecords
from .residual import ResidualArithmetic, distribute, inline_join, receipt

_CONTRACT = "flex.crt_residual_contract"


def _apply(sch, launch, binding):
    block = inline_join(sch)
    loops = list(sch.get_loops(block))
    kernel, intrin = binding
    if kernel:
        outer, inner = sch.split(loops.pop(), factors=[None, kernel.lanes])
        sch.tensorize(inner, intrin, preserve_unit_iters=False)
        loops.append(outer)
    distribute(sch, loops, launch)
    return sch


@dataclass(frozen=True)
class ResidualSchedule:
    """A native trace and program witness tied to the model and generated body."""

    contract: str
    kernel: Optional[ResidualKernel]
    intrin: Optional[str]
    program: str
    key: str
    mod: tvm.IRModule
    trace: tir.schedule.Trace


def _point(contract, binding, sch):
    sch.enter_postproc()
    program = _tir_digest(sch.mod)
    key = _digest("crt.add.schedule", (contract, binding, program, sch.trace.as_json()))
    return ResidualSchedule(contract, *binding, program, key, sch.mod, sch.trace)


@dataclass(frozen=True)
class ResidualSpace(FiniteRecords):
    """Scalar plus every admissible add tile, scheduled in one TuneContext."""

    contract: str
    context: ms.TuneContext
    bindings: tuple
    launch: int
    arithmetic: Optional[ResidualArithmetic]

    def candidates(self):
        schedules = self.context.generate_design_space()
        if len(schedules) != len(self.bindings):
            raise ValueError("unexpected residual design space")
        return tuple(_point(self.contract, b, sch) for b, sch in zip(self.bindings, schedules))

    def _verify(self, point):
        if not isinstance(point, ResidualSchedule) or point.contract != self.contract:
            raise ValueError("wrong residual schedule contract")
        binding = (point.kernel, point.intrin)
        if binding not in self.bindings:
            raise ValueError("unavailable residual tensor intrinsic")
        mod = self.context.mod
        expected = _point(
            self.contract, binding, _apply(tir.Schedule(mod, seed=1), self.launch, binding)
        )
        if (
            point.key != expected.key
            or point.program != expected.program
            or point.trace.as_json() != expected.trace.as_json()
            or not tvm.ir.structural_equal(point.mod, expected.mod)
        ):
            raise ValueError("different residual schedule or trace")
        sch = tir.Schedule(mod, seed=1, debug_mask="all")
        point.trace.apply_to_schedule(sch, remove_postproc=False)
        if (
            not tvm.ir.structural_equal(sch.mod, expected.mod)
            or _tir_digest(sch.mod) != point.program
        ):
            raise ValueError("residual trace replay failed")
        return sch.mod


def _bindings(ex, spec, params, providers):
    from .residual_tensor import register

    yield None, None
    state = ex.assessment.resolution
    entries = getattr(getattr(state.profile, "catalog", None), "residuals", None)
    if not entries or not providers or params is None:
        return
    for entry in entries:
        if (
            entry.family not in state.enabled
            or any(residual_checks(entry, state))
            or spec.shape[-1] % entry.lanes
            or prod(spec.shape) // entry.lanes < spec.launch
        ):
            continue
        provider = providers.get(entry.provider)
        if provider is not None:
            body = provider(entry, params)
            if body is not None:
                yield entry, register(entry, params, body)


def crt_residual_space(ex, task_id, call, *, providers=None, seed=1):
    """Match actual affine buffers and Q31 expressions, then schedule legal exact tiles.

    Providers are explicitly supplied trusted Python functions. A generator
    receives (ResidualKernel, ResidualArithmetic) and returns a C function body
    for two read-only int8_t pointers lhs, rhs and writable int8_t pointer out.
    It can return None to decline. The scalar implementation is always present.
    """
    if providers is not None and not isinstance(providers, Mapping):
        raise ValueError("expected a residual provider mapping")
    task = next((x for x in ex.study.tasks if x.id == task_id), None)
    live = ex.source.preserved.get(call)
    if (
        task is None
        or "crt_residual" not in task.options
        or not any(
            step.task == task_id and step.calls[0] == live
            for v in ex.study.variants
            for step in v.steps
        )
    ):
        raise ValueError("foreign residual task or source call")
    spec = receipt(task)
    mod = ex.tasks[task.id].dispatched[0]
    # Require the pre-existing scalar lowering and the same rounding/CRT policy.
    lower(ex, task, mod)
    from .residual_tensor import parameters

    sch = tir.Schedule(mod)
    block = sch.get(inline_join(sch))
    arithmetic = parameters(sch.mod["main"], block, spec)
    bindings = tuple(_bindings(ex, spec, arithmetic, providers))
    snapshot = ex.study.snapshot.to_dict()
    snapshot.pop("source")
    contract = _digest("crt.add", (snapshot, task.abi, spec, bindings))
    mod = tvm.IRModule({"main": mod["main"].with_attr(_CONTRACT, contract)})

    def schedules(sch):
        return [_apply(tir.Schedule(sch.mod, seed=seed), spec.launch, b) for b in bindings]

    generator = ms.space_generator.ScheduleFn(
        schedules, sch_rules=[], postprocs=[], mutator_probs={}
    )
    context = ms.TuneContext(
        mod=mod,
        target=ex.target,
        space_generator=generator,
        task_name="flex.crt.add." + contract,
        rand_state=seed,
        num_threads=1,
    )
    return ResidualSpace(contract, context, bindings, spec.launch, arithmetic)


def replay(ex, task, call, point, providers):
    space = crt_residual_space(ex, task.id, call, providers=providers)
    result = space._verify(point)
    return tvm.IRModule({"main": result["main"].without_attr(_CONTRACT)})
