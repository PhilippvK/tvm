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

"""Audit explicit trial manifests. No database or schedule is opened by this module."""

from dataclasses import dataclass, fields
from fractions import Fraction
from math import isfinite
from typing import Optional, Tuple

from .._schema import _Node
from .model import Snapshot, Trial, _unique


_MICROSECONDS = {"s": 1000000, "ms": 1000, "us": 1, "ns": Fraction(1, 1000)}
_FAILED_US = 10 ** 10 * _MICROSECONDS["s"]


def _samples(trial):
    return valid_durations_us(trial.samples, trial.unit)


def valid_durations_us(samples, unit):
    """Yield the finite, positive, non-sentinel durations accepted by selection."""
    # Compare decimal input values exactly across units, rounding only for display and JSON.
    unit = _MICROSECONDS[unit]
    for value in samples:
        if value is not None and value > 0:
            us = Fraction(str(value)) * unit
            try:
                displayed = float(us)
            except OverflowError:
                continue
            if us != _FAILED_US and isfinite(displayed) and displayed > 0:
                yield us


@dataclass(frozen=True)
class Review(_Node):
    """Keep the original trial even when its measurements or model features cannot be used."""

    trial: Trial
    mean_us: Optional[float]
    failures: int
    reasons: Tuple[str, ...]
    feature_reasons: Tuple[str, ...]

    @property
    def id(self):
        return self.trial.id

    @property
    def cost(self):
        """Exact mean of this trial's complete repeats, for internal comparisons."""
        if self.reasons:
            return None
        return sum(_samples(self.trial)) / len(self.trial.samples)


def _features(trial):
    features = trial.features
    if features is None:
        return ("no_features",)
    issues = []
    if features.matrix is None:
        issues.append("missing_matrix")
    if features.context != trial.context:
        issues.append("context")
    if features.implementation != trial.task_digest:
        issues.append("implementation")
    if features.catalog != trial.snapshot.catalog:
        issues.append("catalog")
    return tuple(issues)


def _review(snapshot, tasks, trial):
    reasons = [
        f.name
        for f in fields(Snapshot)
        if getattr(snapshot, f.name) != getattr(trial.snapshot, f.name)
    ]
    task = tasks.get(trial.task)
    if task is None:
        reasons.append("unknown_task")
    else:
        if task.digest != trial.task_digest:
            reasons.append("task_digest")
        if task.execution != trial.placement:
            reasons.append("placement")
    if not trial.trace or not all(item.strip() for item in trial.trace):
        reasons.append("empty_trace")
    elif trial.trace[0] == "EnterPostproc" and len(trial.trace) > 1:
        reasons.append("trace_order")
    if not trial.replayed:
        reasons.append("replay")
    if not trial.correct:
        reasons.append("correctness")
    if not trial.launch_ok:
        reasons.append("launch")
    samples = tuple(_samples(trial))
    failures = len(trial.samples) - len(samples)
    if not trial.samples:
        reasons.append("missing_samples")
    elif failures:
        # Never rank a partial measurement by discarding its failed repeats.
        reasons.append("failed_samples")
    mean = None if reasons else float(sum(samples) / len(samples))
    return Review(trial, mean, failures, tuple(reasons), _features(trial))


def review(study, trials):
    """Audit every trial, including unsuccessful and foreign records, in stable ID order."""
    observations = sorted(trials, key=lambda x: x.id)
    _unique((t.id for t in observations), "trial ID")
    tasks = {t.id: t for t in study.tasks}
    return tuple(_review(study.snapshot, tasks, t) for t in observations)
