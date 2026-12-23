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

"""Report missing features and indistinguishable scheduled programs before fitting."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from tvm import ir, tir
from tvm.meta_schedule.arg_info import ArgInfo
from tvm.meta_schedule.feature_extractor import PerStoreFeature
from tvm.meta_schedule.search_strategy import MeasureCandidate

from ..model import _Document, VERSION, _unique
from .extractor import batch
from .schema import MODES, Schema, schema_for


@dataclass(frozen=True)
class Coverage(_Document):
    """Indices refer to the unmodified candidate order. Empty packs are reported separately."""

    schema: Schema
    rows: Tuple[int, ...]
    absent: Tuple[int, ...]
    collisions: Tuple[Tuple[int, ...], ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        if self.absent != tuple(i for i, n in enumerate(self.rows) if n == 0) or any(
            n < 0 for n in self.rows
        ):
            raise ValueError("inconsistent feature coverage")


@dataclass(frozen=True)
class Audit(_Document):
    sites: Tuple[int, ...]
    planned: Tuple[int, ...]
    initializations: Tuple[int, ...]
    unrelated_calls: Tuple[int, ...]
    unknown_invocations: Tuple[int, ...]
    duplicates: Tuple[Tuple[int, ...], ...]
    modes: Tuple[Coverage, ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        _unique((m.schema.mode for m in self.modes), "feature mode")
        counts = (
            self.planned,
            self.initializations,
            self.unrelated_calls,
            self.unknown_invocations,
        )
        if not self.modes or any(
            len(c) != len(self.sites) for c in (*counts, *(m.rows for m in self.modes))
        ):
            raise ValueError("incomplete audit")


def _programs(candidates):
    # A structural hash is only an index. Confirm equality on every hit.
    buckets = defaultdict(list)
    programs = []
    for i, c in enumerate(candidates):
        mod = c.sch.mod
        bucket = buckets[ir.structural_hash(mod)]
        key = next((k for k in bucket if ir.structural_equal(candidates[k].sch.mod, mod)), None)
        if key is None:
            bucket.append(i)
            key = i
        programs.append(key)
    return programs


def _groups(items):
    groups = defaultdict(list)
    for i, key in enumerate(items):
        if key is not None:
            groups[key].append(i)
    return tuple(tuple(g) for g in groups.values() if len(g) > 1)


def _signature(matrix):
    # XGB PackSum converts to float32 and sums row scores. A permutation cannot
    # rescue a collision. Keep repeated rows and normalize signed zeros.
    if not len(matrix):
        return None
    rows = matrix.astype("float32")
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite features cannot be audited")
    rows[rows == 0] = 0
    return tuple(sorted(row.tobytes() for row in rows))


def audit(context, candidates, *, modes=MODES, traces=None):
    """Compare modes using exactly the same ordered batch in a single tuning context."""
    base = PerStoreFeature()
    schemas = tuple(schema_for(mode, int(base.feature_vector_length)) for mode in modes)
    candidates = list(candidates)
    analyses, results = batch(base, context, candidates, schemas, traces)
    programs = _programs(candidates)
    reports = []
    for schema in schemas:
        matrices = results[schema.mode]
        sizes = tuple(map(len, matrices))
        absent = tuple(i for i, n in enumerate(sizes) if not n)
        groups = _groups(map(_signature, matrices))
        collisions = tuple(g for g in groups if len({programs[i] for i in g}) > 1)
        reports.append(Coverage(schema, sizes, absent, collisions))
    return Audit(
        tuple(len(a.sites) for a in analyses),
        tuple(len(a.planned) for a in analyses),
        tuple(len(a.initializations) for a in analyses),
        tuple(a.unrelated_calls for a in analyses),
        tuple(sum(s.invocations is None for s in a.sites) for a in analyses),
        _groups(programs),
        tuple(reports),
    )


@dataclass(frozen=True)
class ContextAudit(_Document):
    context: str
    proposals: Tuple[str, ...]
    audit: Audit
    version: int = VERSION

    def _check(self):
        super()._check()
        if len(self.proposals) != len(self.audit.sites):
            raise ValueError("wrong number of audited proposals")
        _unique(self.proposals, "audited proposal")


@dataclass(frozen=True)
class StudyAudit(_Document):
    plan: str
    contexts: Tuple[ContextAudit, ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        _unique((c.context for c in self.contexts), "audited context")

    def render(self):
        lines = ["FLEX feature coverage for the full eligible queue"]
        for item in self.contexts:
            count = len(item.proposals)
            lines.append(f"{item.context}  candidates {count}  sites {sum(item.audit.sites)}")
            for mode in item.audit.modes:
                lines.append(
                    f"  {mode.schema.mode}  covered {count-len(mode.absent)}/{count}  "
                    f"rows {sum(mode.rows)}  collision groups {len(mode.collisions)}"
                )
        return "\n".join(lines)


def audit_study(planner, *, modes=MODES):
    """Use all eligible candidates, independently of budget and paid outcomes."""
    contexts = []
    for group in planner.spaces.contexts:
        ids = tuple(p.id for p in planner.plan.candidates if p.context == group.id)
        samples = []
        for key in ids:
            candidate = planner.candidates[key]
            sch = tir.Schedule(candidate.mod)
            samples.append(MeasureCandidate(sch, ArgInfo.from_prim_func(sch.mod["main"])))
        traces = [planner.candidates[key].trace for key in ids]
        report = audit(group.context, samples, modes=modes, traces=traces)
        contexts.append(ContextAudit(group.id, ids, report))
    return StudyAudit(planner.plan.id, tuple(contexts))
