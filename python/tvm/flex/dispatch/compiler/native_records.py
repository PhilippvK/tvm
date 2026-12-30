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

"""Match concrete operator bindings and native MetaSchedule observations across runtimes."""

from dataclasses import replace
from hashlib import sha256
from math import isfinite
from statistics import median

import tvm
from tvm import meta_schedule as ms

from ..model import _digest


def operand_signature(ex, task, call):
    """Match an isolated cut to its use in a graph, including all constant values."""

    def describe(value):
        if value is None:
            return None
        return str(value.dtype), value.shape, sha256(value.tobytes()).hexdigest()

    # The fixed builder composes a new variant while preserving original
    # extraction links as provenance. Only active variants own primitives.
    live = ex.source.preserved.get(call)
    arguments = {
        tuple(describe(a) for a in ex._constant_operands(variant.id, live, task))
        for variant in ex.study.variants
        for step in variant.steps
        if step.calls[0] == live and step.task == task.id
    }
    if not arguments:
        raise ValueError("foreign task or source call")
    if len(arguments) != 1:
        raise ValueError("ambiguous physical constants")
    return arguments.pop()


def implementation_signature(ex, task, call):
    """Preserve the original identity domain for existing CRT records."""
    arguments = operand_signature(ex, task, call)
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


class NativeRecords:
    """The space verifies schedules. This mixin checks record metadata and ranks observations."""

    def _trace_reader(self):
        """Return a space-specific decoder to check each stored native trace."""
        raise NotImplementedError

    def commit(self, db, point, run_secs):
        times = [float(v) for v in run_secs]
        if not times or not all(isfinite(x) and x > 0 for x in times):
            raise ValueError(f"{self.record_kind} observations require positive measured times")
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
        mod = self.context.mod
        if not db.has_workload(mod):
            return ()
        decode = self._trace_reader()
        found = {}
        args = [v.as_json() for v in ms.arg_info.ArgInfo.from_prim_func(mod["main"])]
        for record in db.get_top_k(db.commit_workload(mod), len(db)):
            times = [float(t) for t in (record.run_secs or ())]
            if (
                not times
                or not all(isfinite(x) and x > 0 for x in times)
                or not tvm.ir.structural_equal(record.workload.mod, mod)
                or not tvm.ir.structural_equal(record.target, self.context.target)
                or [i.as_json() for i in (record.args_info or ())] != args
            ):
                raise ValueError(f"unmatched {self.record_kind} measurement or native workload")
            selected = decode(record.trace)
            if selected.key in found:
                raise ValueError(f"duplicate {self.record_kind} measurement")
            found[selected.key] = (median(times), selected)
        return tuple(sorted(found.values(), key=lambda x: (x[0], x[1].key)))

    def best(self, db):
        ranked = self.ranked(db)
        if not ranked:
            raise ValueError(f"missing matching {self.record_kind} measurements")
        return ranked[0][1]


class FiniteRecords(NativeRecords):
    """Match fixed schedules by exact trace. Reuse the enumeration across the lookup."""

    record_kind = "CRT"

    def _trace_reader(self):
        candidates = self.candidates()

        def read(trace):
            matches = [p for p in candidates if trace.as_json() == p.trace.as_json()]
            if len(matches) != 1:
                raise ValueError("unmatched CRT measurement or native workload")
            loaded = replace(matches[0], trace=trace)
            self._verify(loaded)
            return loaded

        return read
