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

"""Finite implementation choices at fixed, disjoint Relay boundaries."""

from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

from ..._schema import _Node
from .spatial import Im2Col, PatchPanel
from .crt import CRTContraction
from .residual import CRTResidual
from ..model import CONTROLS, ActivationLayout, ConvLayout, Region, _calls, _required, _unique


@dataclass(frozen=True)
class Implementation(_Node):
    """The scalar compute or a specific kernel in the requested physical layout."""

    kernel: Optional[str] = None
    layout: Optional[ConvLayout] = None
    im2col: Optional[Im2Col] = None
    cpu_ids: Optional[Tuple[int, ...]] = field(default=None, metadata={"omit_none": True})
    activation: Optional[ActivationLayout] = field(default=None, metadata={"omit_none": True})
    qnn: Optional[str] = field(default=None, metadata={"omit_none": True})
    fuse: Optional[str] = field(default=None, metadata={"omit_none": True})
    patch: Optional[PatchPanel] = field(default=None, metadata={"omit_none": True})
    crt: Optional[CRTContraction] = field(default=None, metadata={"omit_none": True})
    residual: Optional[CRTResidual] = field(default=None, metadata={"omit_none": True})

    @property
    def compute_key(self):
        """Two placements may share the same unscheduled input TIR."""
        if self.crt:
            return replace(self, crt=replace(self.crt, launch=0)).to_json()
        if self.residual:
            return replace(self, residual=CRTResidual()).to_json()
        return (replace(self, cpu_ids=None) if self.cpu_ids else self).to_json()

    def _check(self):
        if self.residual and replace(self, residual=None) != Implementation():
            raise ValueError("CRT residual requires an independent descriptor")
        if self.crt and any(
            (
                self.kernel,
                self.layout,
                self.im2col,
                self.cpu_ids,
                self.activation,
                self.fuse and self.qnn != "direct",
                self.patch,
            )
        ):
            raise ValueError("CRT accepts only its descriptor and an optional direct QNN epilogue")
        if self.patch and any((self.kernel, self.layout, self.im2col, self.activation, self.qnn)):
            raise ValueError("use the patch descriptor for the whole spatial implementation")
        if self.fuse is not None and (
            self.fuse != "bias_requantize" or self.kernel or self.activation
        ):
            raise ValueError("fusion requires a QNN anchor and bias_requantize")
        if self.qnn is not None and (
            self.qnn != "direct" or self.kernel or self.im2col or self.activation
        ):
            raise ValueError("direct QNN requires an independent scalar contraction")
        if self.activation and (self.kernel or self.layout or self.im2col):
            raise ValueError("an activation layout is only valid on a scalar intermediate")
        if self.cpu_ids is not None:
            if not (self.kernel or self.patch):
                raise ValueError("per-implementation placement requires a kernel")
            if (
                not self.cpu_ids
                or min(self.cpu_ids) < 0
                or len(set(self.cpu_ids)) != len(self.cpu_ids)
            ):
                raise ValueError("expected distinct nonnegative CPU IDs")
        if self.kernel is not None:
            _required(self, "kernel")
            if self.im2col is not None:
                raise ValueError("im2col cannot reuse a direct kernel contract")


@dataclass(frozen=True)
class Alternative(_Node):
    """Implementations in source order. A fused anchor may stand for its whole chain."""

    id: str
    implementations: Tuple[Implementation, ...]
    priority: int = 0

    def _check(self):
        _required(self, "id")

    def expanded(self, count):
        """Accept both explicit per-call columns and one entry per physical step."""
        if len(self.implementations) == count:
            return self
        result = []
        for impl in self.implementations:
            result.append(impl)
            if impl.fuse:
                result.extend((Implementation(), Implementation()))
        if len(result) != count:
            raise ValueError(f"{self.id} needs one implementation per source or fused step")
        return replace(self, implementations=tuple(result))

    @property
    def control(self):
        return self.id if self.id in CONTROLS else None

    def mode(self, impl):
        if impl.crt or impl.residual or self.control == "default":
            return "fixed"
        if self.control == "trivial":
            return "identity"
        if impl.im2col and impl.im2col.workers > 1:
            return "parallel"
        return "tensorize" if impl.kernel else "serial"


@dataclass(frozen=True)
class Group(_Node):
    """Explicit region choices in addition to the two compiler-provided controls."""

    id: str
    calls: Tuple[str, ...]
    alternatives: Tuple[Alternative, ...]

    def _check(self):
        _required(self, "id")
        _calls(self.calls)
        _unique((opt.id for opt in self.alternatives), "alternative")
        for opt in self.alternatives:
            opt.expanded(len(self.calls))
            if opt.control:
                raise ValueError(
                    f"{opt.id} needs a non-control name and one implementation per source"
                )


def groups_for(assessment, groups, numerical, desired_layout, names):
    """Supply automatic one-call regions for all uncovered occurrences."""
    state = assessment.resolution
    layers = {layer.occurrence_id: layer for layer in assessment.layers}
    explicit = {name for group in groups for name in group.calls}
    if any(
        impl.im2col and impl.fuse
        for g in groups
        for opt in g.alternatives
        for impl in opt.implementations
    ):
        raise ValueError("use a patch panel for fused im2col")
    if sum(len(g.calls) for g in groups) != len(explicit):
        raise ValueError("overlapping groups")
    pending = list(groups)
    for name, layer in layers.items():
        if name in explicit:
            continue
        options = [Alternative("scalar", (Implementation(),))]
        for c in layer.candidates:
            if not c.reasons:
                key = c.kernel_id
                options.append(
                    Alternative(
                        key, (Implementation(key),), state.profile.catalog.get(key).priority
                    )
                )
        pending.append(Group(names[name], (name,), options))
    _unique((g.id for g in pending), "group")
    for group in pending:
        r = Region.bind(
            assessment, group.id, group.calls, numerical=numerical, fallback=group.id + ".default"
        )
        if r.calls != group.calls:
            raise ValueError(f"{r.id} requires calls in source order")
        default = Alternative("default", tuple(Implementation(layers[n].selected) for n in r.calls))
        trivial = Alternative("trivial", tuple(Implementation() for n in r.calls))
        choices = (default, trivial, *(opt.expanded(len(r.calls)) for opt in group.alternatives))
        if desired_layout is not None:
            for opt in choices:
                for name, impl in zip(r.calls, opt.implementations):
                    work = assessment.report.workloads[layers[name].workload_id]
                    if "data_layout" in work.attributes:
                        layout = impl.layout.data if impl.layout else work.attributes["data_layout"]
                        if layout != desired_layout:
                            raise ValueError(
                                f"global layout {desired_layout} conflicts with {name} in {opt.id}"
                            )
        yield r, choices


def propagate(report, specs):
    """Offer the producer's view on every proven intermediate in the same alternative.

    Graph selection may still mix in any original implementation and pay for a view.
    """
    from ..layouts import activation_input, logical_layouts
    from ...workload import Edge

    source = logical_layouts(report)
    calls = {c.id: c for c in report.occurrences}

    def extend(region, option):
        if not any(i.layout or i.activation for i in option.implementations):
            return option
        actual = {}
        result = []
        for name, impl in zip(region.calls, option.implementations):
            call = calls[name]
            work = report.workloads[call.workload_id]
            index = activation_input(report, call, work, source)
            edge = Edge(name, 0)
            if impl.activation:
                if index != impl.activation.index or source[edge] != impl.activation.source:
                    raise ValueError(f"{name} cannot carry this activation layout")
            elif index is not None and impl == Implementation():
                before = actual.get(call.arguments[index])
                if before in ("NHWC", "NCHW") and before != source[edge]:
                    impl = replace(impl, activation=ActivationLayout(source[edge], before, index))
            spec = impl.layout or impl.activation
            if spec:
                actual[edge] = spec.output
            result.append(impl)
        return replace(option, implementations=tuple(result))

    return [(r, tuple(extend(r, opt) for opt in choices)) for r, choices in specs]


def independent_group(source, options):
    """Align independent choices in columns for extraction, never enumerate their product."""
    from collections.abc import Mapping

    if not isinstance(options, Mapping):
        raise ValueError("per_call requires a mapping of original call IDs to implementations")
    unknown = set(options) - source.preserved.keys()
    if unknown:
        raise ValueError(f"unknown or folded source calls: {sorted(unknown)}")
    calls = tuple(source.preserved)
    baseline = Implementation()
    columns = []
    for name in calls:
        requested = tuple(options.get(name, ()))
        if any(not isinstance(impl, Implementation) for impl in requested):
            raise ValueError(f"{name} requires Implementation objects")
        values = (baseline, *requested)
        _unique((v.to_json() for v in values), f"{name} implementation")
        columns.append(values)
    candidates = tuple(
        Alternative(
            f"option{i}" if i else "base",
            tuple(row[i] if i < len(row) else baseline for row in columns),
        )
        for i in range(max(map(len, columns)))
    )
    return Group("graph", calls, candidates)
