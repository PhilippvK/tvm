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

"""Native MetaSchedule on a checked CRT implementation after physical dispatch.

The Relay task fixes the compute, packing, provider and numerical contract.
The second workload is the actual AOT TIR, including the imported C kernel.
Only the ordered OC loop and the disjoint output groups are scheduled. This
keeps the private panel and the output transform's channel dependence.
"""

from dataclasses import dataclass

import tvm
from tvm import meta_schedule as ms, tir

from ..model import _digest
from .crt_lower import lower
from .extraction import _tir_digest
from .native_records import FiniteRecords, implementation_signature

_CONTRACT = "flex.crt_contract"


def _workload(mod, contract, launch):
    """Recover two schedule handles from the CRT emitter's serial or parallel TIR."""
    fn = mod["main"]
    loops = {}

    def region(buf):
        return tir.BufferRegion(
            buf, [tvm.ir.Range.from_min_extent(tir.const(0, i.dtype), i) for i in buf.shape]
        )

    regions = [region(fn.buffer_map[p]) for p in fn.params]

    def wrap(name, body):
        # Opaque imported calls may access any part of their declared buffers.
        # Keep conservative regions. Only the emitter's proven row partition
        # can become parallel. The OC axis may be unrolled, never reordered.
        return tir.BlockRealize([], True, tir.Block([], regions[:-1], regions[-1:], name, body))

    def rewrite(loop):
        name = loop.loop_var.name
        if name not in ("row", "oc"):
            return None
        width = launch if name == "row" else 0
        if (
            name in loops
            or int(loop.min) != 0
            or not isinstance(loop.extent, tir.IntImm)
            or int(loop.extent) < 1
            or loop.kind != (tir.ForKind.PARALLEL if width else tir.ForKind.SERIAL)
            or dict(loop.annotations) != ({"tir.parallel_num_tasks": width} if width else {})
        ):
            raise ValueError("unknown CRT loop or worker contract")
        loops[name] = int(loop.extent)
        return tir.For(
            loop.loop_var, loop.min, loop.extent, tir.ForKind.SERIAL, wrap("crt_" + name, loop.body)
        )

    body = tir.stmt_functor.ir_transform(fn.body, None, rewrite, ["tir.For"])
    if set(loops) != {"row", "oc"}:
        raise ValueError("missing CRT loop")
    func = fn.with_body(wrap("root", body)).with_attr(_CONTRACT, contract)
    return tvm.IRModule({"main": func}), loops["oc"]


def _apply(sch, launch, factor):
    # Work from the inside out. On TVM 0.18 splitting below the replaced
    # parallel loop can mutate a shared Allocate subtree of the input module.
    oc = sch.get_loops(sch.get_block("crt_oc"))[-1]
    if factor > 1:
        _, inner = sch.split(oc, factors=[None, factor])
        sch.unroll(inner)
    if launch:
        (row,) = sch.get_loops(sch.get_block("crt_row"))
        sch.parallel(row)
        sch.annotate(row, "tir.parallel_num_tasks", launch)
    return sch


def _point(contract, factor, sch):
    sch.enter_postproc()
    program = _tir_digest(sch.mod)
    key = _digest("crt.schedule", (contract, factor, program, sch.trace.as_json()))
    return CRTSchedule(contract, factor, program, key, sch.mod, sch.trace)


@dataclass(frozen=True)
class CRTSchedule:
    """A native trace and a redundant program witness, checked again at build time."""

    contract: str
    factor: int
    program: str
    key: str
    mod: tvm.IRModule
    trace: tir.schedule.Trace


def _verify(mod, launch, extent, point):
    if not isinstance(point, CRTSchedule) or point.contract != str(mod["main"].attrs[_CONTRACT]):
        raise ValueError("wrong CRT schedule contract")
    factor = point.factor
    if type(factor) is not int or factor < 1 or extent % factor:
        raise ValueError("unsupported CRT factor")
    expected = _point(point.contract, factor, _apply(tir.Schedule(mod, seed=1), launch, factor))
    if (
        point.key != expected.key
        or point.program != expected.program
        or point.trace.as_json() != expected.trace.as_json()
        or not tvm.ir.structural_equal(point.mod, expected.mod)
    ):
        raise ValueError("stale CRT trace or program")
    sch = tir.Schedule(mod, seed=1, debug_mask="all")
    point.trace.apply_to_schedule(sch, remove_postproc=False)
    if not tvm.ir.structural_equal(sch.mod, expected.mod) or _tir_digest(sch.mod) != point.program:
        raise ValueError("CRT trace replay failed")
    return sch.mod


def replay(ex, task, call, program, point):
    launch = task.options["crt"]["launch"]
    mod, extent = _workload(program, implementation_signature(ex, task, call), launch)
    result = _verify(mod, launch, extent, point)
    return tvm.IRModule({"main": result["main"].without_attr(_CONTRACT)})


@dataclass(frozen=True)
class CRTSpace(FiniteRecords):
    """A finite, deterministic context. Times in a TuningRecord are seconds."""

    contract: str
    context: ms.TuneContext
    factors: tuple
    launch: int
    extent: int

    def candidates(self):
        schedules = self.context.generate_design_space()
        if len(schedules) != len(self.factors):
            raise ValueError("unexpected CRT design space")
        return tuple(
            _point(self.contract, factor, sch) for factor, sch in zip(self.factors, schedules)
        )

    def _verify(self, point):
        if not isinstance(point, CRTSchedule) or point.factor not in self.factors:
            raise ValueError("unproposed CRT factor")
        return _verify(self.context.mod, self.launch, self.extent, point)


def crt_space(ex, task_id, call, *, factors=(1, 2), seed=1):
    """Create one MetaSchedule context for the dispatched CRT implementation at call."""
    task = next((t for t in ex.study.tasks if t.id == task_id), None)
    if task is None or "crt" not in task.options:
        raise ValueError("expected a CRT contraction")
    contract = implementation_signature(ex, task, call)
    program = lower(ex, task, ex.tasks[task.id].dispatched[0])
    launch = task.options["crt"]["launch"]
    mod, extent = _workload(program, contract, launch)
    factors = tuple(factors)
    if (
        not factors
        or len(set(factors)) != len(factors)
        or any(type(f) is not int or f < 1 or extent % f for f in factors)
    ):
        raise ValueError("use distinct positive factors dividing the output loop")

    def schedules(sch):
        # Schedule::Copy in 0.18 omits references below legacy Allocate/Let
        # statements. Re-index each complete TIR module independently.
        return [_apply(tir.Schedule(sch.mod, seed=seed), launch, f) for f in factors]

    generator = ms.space_generator.ScheduleFn(
        schedules, sch_rules=[], postprocs=[], mutator_probs={}
    )
    context = ms.TuneContext(
        mod=mod,
        target=ex.target,
        space_generator=generator,
        task_name="flex.crt." + contract,
        rand_state=seed,
        num_threads=1,
    )
    return CRTSpace(contract, context, factors, launch, extent)
