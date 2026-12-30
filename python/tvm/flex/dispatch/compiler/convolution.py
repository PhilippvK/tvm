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

"""Native convolution search and replay per logical occurrence."""

from dataclasses import dataclass
from math import isfinite
from statistics import median

import tvm
from tvm import meta_schedule as ms, tir

from ..model import _digest
from .auto_dense import _same_decisions
from .convolution_plan import groups
from .convolution_rules import _postprocess, generator
from .convolution_tile import arithmetic, register_stages
from .crt_schedule import _CRTRecords
from .extraction import _tir_digest
from .history import _trace_value


@dataclass(frozen=True)
class ConvolutionSchedule:
    """An arithmetic trace, its selected branch and an independently checked witness."""

    contract: str
    task_ids: tuple
    task: str
    program: str
    key: str
    mod: tvm.IRModule
    trace: tir.schedule.Trace
    symbols: tuple
    access: str
    private_bytes: int


def _point(contract, ids, region, sch):
    program = _tir_digest(sch.mod)
    task = region.task.id
    key = _digest("conv.schedule", (contract, task, program, _trace_value(sch.trace.as_json())))
    return ConvolutionSchedule(
        contract,
        ids,
        task,
        program,
        key,
        sch.mod,
        sch.trace,
        region.symbols,
        region.access,
        region.private,
    )


class ConvolutionSpace(_CRTRecords):
    """One TuneContext per compatible set of operands and worker constraints.

    The native database contains the actual arithmetic and full trace. No
    decision is reconstructed from the ordinal of a candidate or its timing.
    """

    def __init__(self, physical, regions, extraction, seed, strategy):
        self._ex = extraction
        self._regions = {r.task.id: register_stages(r) for r in regions}
        self.task_ids = tuple(sorted(self._regions))
        self.contract = _digest(
            "conv.group",
            (physical, tuple((key, self._regions[key].identity) for key in self.task_ids)),
        )
        mod = arithmetic(regions[0], self.contract)
        for region in regions[1:]:
            if not tvm.ir.structural_equal(mod, arithmetic(region, self.contract)):
                raise ValueError("incompatible convolution programs")
        self.context = ms.TuneContext(
            mod=mod,
            target=extraction.target,
            task_name="conv_" + self.contract,
            rand_state=seed,
            num_threads=1,
            search_strategy=strategy,
            space_generator=generator(tuple(self._regions.values())),
        )
        self._sketches = tuple(self.context.generate_design_space())

    def candidates(self):
        """One seeded representative per rule branch. This does not exhaust the tiles."""
        result = []
        for sketch in self._sketches:
            sch = sketch.copy()
            sch.enter_postproc()
            region = _postprocess(sch, self._regions)
            result.append(_point(self.contract, self.task_ids, region, sch))
        return tuple(result)

    def _checked(self, trace):
        inst, decisions = trace.as_json()
        cuts = [i for i, v in enumerate(inst) if v[0] == "EnterPostproc"]
        if len(cuts) != 1:
            raise ValueError("expected one complete convolution postprocessing pass")
        prefix = inst[: cuts[0]]
        samples = [i for i, v in enumerate(prefix) if v[0].startswith("Sample")]
        if (
            not samples
            or len(samples) != len(decisions)
            or sorted(i for i, v in decisions if v is not None) != samples
            or not any(_same_decisions(s.trace, prefix) for s in self._sketches)
        ):
            raise ValueError("unknown convolution rule or missing decisions")
        sch = tir.Schedule(self.context.mod, seed=1)
        # Apply only the admitted prefix. Recreate every postprocessing
        # operation against the current registry and compare the entire trace.
        try:
            tir.schedule.Trace.apply_json_to_schedule([prefix, decisions], sch)
            sch.enter_postproc()
            region = _postprocess(sch, self._regions)
        except tvm.error.TVMError as err:
            raise ValueError("invalid native convolution trace") from err
        if _trace_value(sch.trace.as_json()) != _trace_value([inst, decisions]):
            raise ValueError("unexpected convolution rewrite or decision")
        return _point(self.contract, self.task_ids, region, sch)

    def resolve(self, schedule):
        """Check a native search proposal before compiling or charging it."""
        result = self._checked(schedule.trace)
        if not tvm.ir.structural_equal(result.mod, schedule.mod):
            raise ValueError("schedule and convolution trace disagree")
        return result

    def _verify(self, point):
        if not isinstance(point, ConvolutionSchedule) or point.contract != self.contract:
            raise ValueError("foreign convolution schedule")
        checked = self.resolve(point)
        if any(
            getattr(checked, k) != getattr(point, k)
            for k in (
                "contract",
                "task_ids",
                "task",
                "key",
                "program",
                "symbols",
                "access",
                "private_bytes",
            )
        ):
            raise ValueError("stale convolution schedule")
        return checked

    def lower(self, point):
        """Return the checked complete operator, including the graph's ABI and worker policy.

        The cost model sees the smaller arithmetic region. Deployment and
        measurement must account for all position groups and view bindings.
        """
        from .convolution_lower import lower

        checked = self._verify(point)
        return lower(self._ex, self._regions[checked.task], checked.mod)

    def ranked(self, db):
        if not db.has_workload(self.context.mod):
            return ()
        args = ms.arg_info.ArgInfo.from_prim_func(self.context.mod["main"])
        found = {}
        for record in db.get_top_k(db.commit_workload(self.context.mod), len(db)):
            times = [float(t) for t in (record.run_secs or ())]
            if (
                not times
                or not all(isfinite(t) and t > 0 for t in times)
                or not tvm.ir.structural_equal(record.workload.mod, self.context.mod)
                or not tvm.ir.structural_equal(record.target, self.context.target)
                or [i.as_json() for i in (record.args_info or ())] != [i.as_json() for i in args]
            ):
                raise ValueError("unmatched convolution record")
            checked = self._checked(record.trace)
            if checked.key in found:
                raise ValueError("duplicate convolution measurement")
            found[checked.key] = (median(times), checked)
        return tuple(sorted(found.values(), key=lambda x: (x[0], x[1].key)))


def convolution_spaces(extraction, call, *, task_ids=None, seed=1, search_strategy=None):
    """Partition compatible convolution choices before giving each one a union child.

    Specify task_ids to require particular legal contracts. Automatic admission
    excludes unaligned panels. Keep fixed implementations as separate controls.
    A strategy factory, when provided, returns a fresh strategy per context.
    Create spaces for every call stored in a native JSON database before
    opening it. TVM reconstructs its Tensorize instructions eagerly.
    """
    partitions = groups(extraction, call, task_ids)
    return tuple(
        ConvolutionSpace(
            key, items, extraction, seed, search_strategy() if search_strategy else None
        )
        for key, items in partitions.items()
    )


def build_convolution_candidate(extraction, tasks, *, schedules, mod_name="default"):
    """Build verified native schedules and explicit fixed choices in the same graph."""
    from .fixed import build_candidate

    if not schedules:
        raise ValueError("supply at least one native convolution schedule")
    programs = {}
    for call, point in schedules.items():
        if not isinstance(point, ConvolutionSchedule) or tasks.get(call) != point.task:
            raise ValueError("wrong convolution schedule or task assignment")
        spaces = convolution_spaces(extraction, call, task_ids=point.task_ids)
        if len(spaces) != 1:
            raise ValueError("incompatible physical workloads in record")
        space = spaces[0]
        programs[call] = (point, space.lower(point))
    return build_candidate(extraction, tasks, "graph.convolution", mod_name, convolutions=programs)
