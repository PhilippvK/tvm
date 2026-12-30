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

from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from statistics import median

import tvm
from tvm import meta_schedule as ms, relay, tir

from ..model import _digest
from .crt_lower import lower
from .extraction import _tir_digest

_CONTRACT = "flex.crt_contract"


def _operands(ex, task, call):
    """Match an isolated cut to its use in a graph, including all constant values."""
    live = ex.source.preserved.get(call)
    uses = [
        (v.id, live)
        for v in ex.study.variants
        for step in v.steps
        if step.calls[0] == live and step.task == task.id
    ]
    if not uses:
        raise ValueError("foreign CRT task or source call")
    occurrence = next(c for c in ex.assessment.report.occurrences if c.id == live)

    def inputs(use):
        result = []
        for arg in ex._primitives[use].arguments:
            value = (
                arg
                if isinstance(arg, relay.Constant)
                else ex._constants.get(occurrence.arguments[arg].source)
            )
            if value is None:
                result.append(None)
            else:
                data = value.data.numpy()
                result.append((str(data.dtype), data.shape, sha256(data.tobytes()).hexdigest()))
        return tuple(result)

    arguments = {inputs(key) for key in uses}
    if len(arguments) != 1:
        raise ValueError("ambiguous CRT constants")
    return arguments.pop()


def _identity(ex, task, call):
    arguments = _operands(ex, task, call)
    occurrence = next(
        c for c in ex.assessment.report.occurrences if c.id == ex.source.preserved[call]
    )
    snapshot = ex.study.snapshot.to_dict()
    snapshot.pop("source")
    # Stack thresholds are graph-wide. The allocation size, number of workers
    # and admitted scratch are checked for every use by crt_lower.lower.
    options = {k: v for k, v in task.options.items() if k != "tir.max_stack_alloca"}
    return _digest(
        "crt.workload",
        (
            snapshot,
            occurrence.workload_id,
            task.abi,
            task.kernel,
            task.packing,
            options,
            task.private_bytes,
            arguments,
        ),
    )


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
    mod, extent = _workload(program, _identity(ex, task, call), launch)
    result = _verify(mod, launch, extent, point)
    return tvm.IRModule({"main": result["main"].without_attr(_CONTRACT)})


class _CRTRecords:
    """Common database checks for finite native spaces, independent of the schedule rule."""

    def commit(self, db, point, run_secs):
        times = [float(v) for v in run_secs]
        if not times or not all(isfinite(x) and x > 0 for x in times):
            raise ValueError("CRT observations require positive measured times")
        self._verify(point)
        db.commit_tuning_record(
            ms.database.TuningRecord(
                point.trace,
                db.commit_workload(self.context.mod),
                times,
                self.context.target,
                ms.arg_info.ArgInfo.from_prim_func(self.context.mod["main"]),
            )
        )

    def ranked(self, db):
        """Return verified measurements ordered by median and a stable identity."""
        if not db.has_workload(self.context.mod):
            return ()
        candidates = self.candidates()
        found = {}
        expected_args = ms.arg_info.ArgInfo.from_prim_func(self.context.mod["main"])
        for record in db.get_top_k(db.commit_workload(self.context.mod), len(db)):
            matches = [p for p in candidates if record.trace.as_json() == p.trace.as_json()]
            times = [float(t) for t in (record.run_secs or ())]
            if (
                len(matches) != 1
                or not times
                or not all(isfinite(x) and x > 0 for x in times)
                or not tvm.ir.structural_equal(record.target, self.context.target)
                or [i.as_json() for i in (record.args_info or ())]
                != [i.as_json() for i in expected_args]
                or not tvm.ir.structural_equal(record.workload.mod, self.context.mod)
            ):
                raise ValueError("unmatched CRT measurement or native workload")
            point = matches[0]
            if point.key in found:
                raise ValueError("duplicate CRT measurement")
            loaded = replace(point, trace=record.trace)
            self._verify(loaded)
            found[point.key] = (median(times), loaded)
        return tuple(sorted(found.values(), key=lambda x: (x[0], x[1].key)))

    def best(self, db):
        ranked = self.ranked(db)
        if not ranked:
            raise ValueError("missing matching CRT measurements")
        return ranked[0][1]


@dataclass(frozen=True)
class CRTSpace(_CRTRecords):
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
    contract = _identity(ex, task, call)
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
