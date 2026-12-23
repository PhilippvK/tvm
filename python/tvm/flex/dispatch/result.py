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

"""Serializable decisions, source assignments and separate work and cost summaries."""

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

from .._schema import _Node
from .model import VERSION, Study, _Document
from .records import Review


@dataclass(frozen=True)
class StepCost(_Node):
    task: str
    count: int
    record: Optional[str]
    mean_us: Optional[float]
    cost_us: Optional[float]
    samples: int
    failures: int
    trials: int
    failed_trials: int


@dataclass(frozen=True)
class Row(_Node):
    id: str
    status: str
    cost_us: Optional[float]
    steps: Tuple[StepCost, ...]
    reasons: Tuple[str, ...]


@dataclass(frozen=True)
class Decision(_Node):
    id: str
    winner: Optional[str]
    fallback: Optional[str]
    reason: str
    cost_us: Optional[float]
    candidates: Tuple[Row, ...]


@dataclass(frozen=True)
class Estimate(_Node):
    """Known complete contributions and any unresolved regions or fixed transitions."""

    total_us: Optional[float]
    known_us: float
    unresolved: Tuple[str, ...]


@dataclass(frozen=True)
class Counts(_Node):
    occurrences: int
    regions: int
    executions: int
    tasks: int
    variants: int
    eligible: int
    measured: int
    contexts: int
    trials: int


@dataclass(frozen=True)
class Result(_Document):
    """All assignments refer to the embedded study, independent of any database ordering."""

    study: Study
    target_snapshot: Mapping[str, object]
    baseline: str
    trials: Tuple[Review, ...]
    regions: Tuple[Decision, ...]
    estimate: Estimate
    controls: Mapping[str, Estimate]
    counts: Counts
    compile_us: float
    tuning_us: float
    packing_us: float
    storage_bytes: int
    version: int = VERSION

    def tasks_for(self, call_id, *, allow_fallback=False):
        """Resolve the winning source assignment. Fallbacks require explicit opt-in."""
        region = next((r for r in self.study.regions if call_id in r.calls), None)
        if region is None:
            raise ValueError(f"unknown source call {call_id}")
        row = next(r for r in self.regions if r.id == region.id)
        name = row.winner or (row.fallback if allow_fallback else None)
        if name is None:
            return ()
        variant = next(v for v in self.study.variants if v.id == name)
        tasks = {t.id: t for t in self.study.tasks}
        return tuple(tasks[s.task] for s in variant.steps if call_id in s.calls)
