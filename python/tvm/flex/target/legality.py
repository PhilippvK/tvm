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

"""Join source workload evidence with a resolved target before target-specific rewrites."""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

from .._schema import _Node
from ..intrin.match import Candidate, select
from ..workload import Quantization, Report
from ..workload.schema import integer_range
from .binding import Resolution, resolve


@dataclass(frozen=True)
class Recode(_Node):
    """Full-domain affine recoding, in widened arithmetic before the destination cast."""

    source: Quantization
    destination: Quantization
    delta: int

    def _check(self):
        if self.source.zero_point is None:
            raise ValueError("unknown zero_point")
        shifted = tuple(z + self.delta for z in self.source.zero_point)
        if (
            replace(self.source, dtype=self.destination.dtype, zero_point=shifted)
            != self.destination
        ):
            raise ValueError("recoding must preserve the affine mapping on every channel")
        lo, hi = integer_range(self.source.dtype)
        lower, upper = integer_range(self.destination.dtype)
        if lo + self.delta < lower or hi + self.delta > upper:
            raise ValueError("recoding does not cover the full source range")


def exact_recode(quantization, dtype):
    """Prove (x + delta) - (z + delta) == x - z for every storage code.

    This does not authorize an instruction or a graph rewrite. A kernel must
    also support the new zero points, compensation, accumulator and rounding.
    """
    lo, hi = integer_range(quantization.dtype)
    lower, upper = integer_range(dtype)
    if upper - lower < hi - lo:
        raise ValueError(f"cannot narrow {quantization.dtype} to {dtype} losslessly")
    if quantization.zero_point is None:
        raise ValueError("cannot prove recoding with unknown zero_point")
    delta = 0 if lower <= lo and hi <= upper else lower - lo
    shifted = tuple(z + delta for z in quantization.zero_point)
    return Recode(quantization, replace(quantization, dtype=dtype, zero_point=shifted), delta)


@dataclass(frozen=True)
class Layer(_Node):
    """Constraints on one occurrence. A weight may be shared across occurrences."""

    occurrence_id: str
    workload_id: str
    scalar_errors: Tuple[str, ...]
    rewrite_blockers: Tuple[str, ...]
    weight_spaces: Tuple[str, ...]
    eligible_families: Tuple[str, ...]
    candidates: Tuple[Candidate, ...] = ()
    selected: Optional[str] = None
    constant_only: bool = False


@dataclass(frozen=True)
class Assessment(_Node):
    """Scalar prerequisites and candidate evidence, without changing the input module."""

    resolution: Resolution
    report: Report
    layers: Tuple[Layer, ...]

    def require_scalar(self):
        """Check declared data types and per-constant capacity before strategy selection."""
        for layer in self.layers:
            if layer.scalar_errors:
                message = ", ".join(layer.scalar_errors)
                raise ValueError(
                    f"flex_cpu profile={self.resolution.profile.name} occurrence={layer.occurrence_id}: "
                    f"{message}"
                )
        return self


def _data_types(work):
    # Scales and offsets are QNN metadata. Widths of internal predicates and
    # shape calculations do not constrain the target's ML data types.
    inputs = work.inputs
    if work.quantization:
        count = max(1, 1 + max(q.index for q in work.quantization))
        inputs = inputs[:count]
    return {t.dtype for t in (*inputs, *work.outputs) if t.dtype != "bool"}


def _layer(resolution, occurrence, work, constant_only, *, tuning=False):
    profile = resolution.profile
    errors, blockers = [], []
    spaces = ()
    if not work.supported:
        blockers.append(f"unsupported workload {work.op}")
    missing = _data_types(work).difference(profile.core.isa.scalar_dtypes)
    if missing:
        errors.append("unavailable scalar data types " + ", ".join(sorted(missing)))
    if occurrence.weight is not None:
        size = occurrence.weight.analysis.raw_bytes
        regions = profile.board.memory
        spaces = tuple(m.name for m in regions if m.size_bytes is not None and m.size_bytes >= size)
        # An absent size is unknown, never positive evidence of capacity.
        if regions and not spaces and all(m.size_bytes is not None for m in regions):
            errors.append(f"no declared memory space fits a weight of {size} bytes")
    if any(q.zero_point is None or q.scale is None for q in work.quantization):
        blockers.append("unknown quantization parameters")
    acc = work.accumulator
    if acc is not None and acc.dtype.startswith(("int", "uint")):
        if acc.fits is None:
            blockers.append("unknown accumulator bounds")
        elif not acc.fits:
            blockers.append(f"possible {acc.dtype} accumulator overflow")
    # Requested families alone never establish an implementation match.
    layer = Layer(
        occurrence.id,
        occurrence.workload_id,
        tuple(errors),
        tuple(blockers),
        spaces,
        (),
        constant_only=constant_only,
    )
    return (
        select(resolution, work, occurrence, layer, tuning=tuning)
        if resolution.requested
        else layer
    )


def assess(target, report, *, runtime=None):
    """Resolve and check each source occurrence. Keep diagnostics separate from the graph.

    A matching memory size only establishes a necessary condition for a
    single contiguous constant. It proves neither placement nor total fit.
    """
    return _assess(resolve(target, runtime=runtime), report)


def _assess(resolution, report, *, tuning=False):
    # FoldConstant uses an ordinary host evaluator. Do not introduce a
    # device-only operator inside a subgraph independent of runtime inputs.
    dynamic = {arg.id for arg in report.inputs}
    layers = []
    for c in report.occurrences:
        if any(edge.source in dynamic for edge in c.arguments):
            dynamic.add(c.id)
        layers.append(
            _layer(
                resolution, c, report.workloads[c.workload_id], c.id not in dynamic, tuning=tuning
            )
        )
    return Assessment(resolution, report, tuple(layers))


def _checked_graph(mod, params, target, runtime, pass_config):
    """Assess the graph consumed by Relay passes and by MetaSchedule extraction."""
    from tvm.ir.transform import PassContext
    from tvm.flex import FlexTargetError
    from ..workload.graph import _analyze

    config = PassContext.current().config if pass_config is None else pass_config
    rounding = bool(
        config.get("tir.tflite_double_rounding") or mod.get_attr("tir.tflite_double_rounding")
    )
    try:
        typed, graph, report = _analyze(mod, params, "relay", rounding)
        return typed, graph, assess(target, report, runtime=runtime).require_scalar()
    except ValueError as err:
        raise FlexTargetError(str(err)) from err


def check_lowering(mod, params, target, runtime=None, pass_config=None):
    """Check without changing the execution plan, including multi-target modules."""
    return _checked_graph(mod, params, target, runtime, pass_config)[2]


def prepare_lowering(mod, params, target, runtime=None, pass_config=None, *, plan=None):
    """Use one typed graph and one assessment for both selection and rewriting."""
    typed, graph, assessment = _checked_graph(mod, params, target, runtime, pass_config)
    if plan is not None:
        return plan.materialize(typed, graph, assessment), {}
    if not any(layer.selected for layer in assessment.layers):
        return mod, params
    from ..intrin.lowering import rewrite

    # All named parameters have already been bound on the private typed copy.
    return rewrite(typed, graph, assessment), {}
