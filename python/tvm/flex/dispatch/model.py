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

"""Immutable evidence and explicit, fixed-boundary alternatives for offline comparison."""

from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
from typing import Mapping, Optional, Tuple

from .._schema import _Node, _convert, _unique_pairs, canonical_json
from ..target import ExecutionPlan, plan_execution
from ..workload import Edge, Tensor


VERSION = 1
CONTROLS = ("default", "trivial")


def _digest(kind, data):
    text = f"flex.dispatch.{kind}.v{VERSION}\n{canonical_json(data)}"
    return hashlib.sha256(text.encode()).hexdigest()


def _required(obj, *fields):
    for name in fields:
        if not getattr(obj, name).strip():
            raise ValueError(f"{name} must be nonempty")


def _unique(values, label):
    values = tuple(values)
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {label}")


def _calls(calls):
    if not calls or not all(c.strip() for c in calls):
        raise ValueError("calls must be nonempty")
    _unique(calls, "source call")


class _Document(_Node):
    @classmethod
    def from_json(cls, text):
        """Decode a versioned document, rejecting missing, duplicate and unknown keys."""
        raw = json.loads(text, object_pairs_hook=_unique_pairs)
        if not isinstance(raw, dict) or "version" not in raw:
            raise ValueError("version is required")
        return _convert(raw, cls, cls.__name__)

    def _check(self):
        if self.version != VERSION:
            raise ValueError(f"unsupported version {self.version}")


@dataclass(frozen=True)
class Resources(_Node):
    """Available runtime and scratch budget after reserving live buffers."""

    provider: str
    workers: int
    scratch_bytes: int
    topology: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)
    pinning: bool = False

    def _check(self):
        _required(self, "provider")
        if self.workers <= 0 or self.scratch_bytes < 0:
            raise ValueError("expected positive workers and nonnegative scratch_bytes")


@dataclass(frozen=True)
class Snapshot(_Node):
    """Compatibility keys. The assessment supplies the complete source and target documents."""

    source: str
    target: str
    catalog: str
    compiler: str
    toolchain: str
    protocol: str
    resources: Resources

    @classmethod
    def capture(cls, assessment, *, compiler, toolchain, protocol, resources):
        """Bind to the typed report, resolved machine options and embedded kernel definitions."""
        resolution = assessment.resolution
        catalog = getattr(resolution.profile, "catalog", None)
        return cls(
            _digest("source", assessment.report),
            resolution.digest,
            catalog.digest if catalog is not None else "none",
            compiler,
            toolchain,
            protocol,
            resources,
        )

    def _check(self):
        _required(self, "source", "target", "catalog", "compiler", "toolchain", "protocol")


@dataclass(frozen=True)
class Port(_Node):
    edge: Edge
    tensor: Tensor


@dataclass(frozen=True)
class Interface(_Node):
    """Ordered external ports and the required arithmetic and rounding contract."""

    inputs: Tuple[Port, ...]
    outputs: Tuple[Port, ...]
    numerical: str

    def _check(self):
        _required(self, "numerical")
        if not self.outputs:
            raise ValueError("an interface requires output ports")
        for group in (self.inputs, self.outputs):
            _unique((p.edge for p in group), "interface port")


def _members(report, calls):
    _calls(calls)
    names = set(calls)
    found = [c for c in report.occurrences if c.id in names]
    if len(found) != len(names):
        raise ValueError(f"unknown source calls {sorted(names.difference(c.id for c in found))}")
    return found


def _live_edges(report, names):
    """Output ports visible to a user outside a region or a fused task."""
    external = set(report.outputs)
    for c in report.occurrences:
        if c.id not in names:
            external.update(c.arguments)
    return external


@dataclass(frozen=True)
class Region(_Node):
    """A disjoint set of source calls executed together at a fixed boundary."""

    id: str
    calls: Tuple[str, ...]
    interface: Interface
    executions: int = 1
    fallback: Optional[str] = None

    @classmethod
    def bind(cls, assessment, name, calls, *, numerical, **kwargs):
        report = assessment.report
        members = _members(report, calls)
        names = {c.id for c in members}
        external = _live_edges(report, names)
        inputs = {}
        outputs = []
        for c in members:
            work = report.workloads[c.workload_id]
            for edge, tensor in zip(c.arguments, work.inputs):
                if edge.source not in names:
                    if edge in inputs:
                        previous = inputs[edge].tensor
                        if (
                            previous.shape != tensor.shape
                            or previous.dtype != tensor.dtype
                            or (previous.axes and tensor.axes and previous.axes != tensor.axes)
                        ):
                            raise ValueError(
                                f"inconsistent input views of {edge.source}.{edge.port}"
                            )
                        if previous.logical_dtype != tensor.logical_dtype:
                            # A raw consumer (e.g. cast) and a quantized consumer
                            # share storage. Keep the common physical port here.
                            # Each workload still owns its interpretation and scales.
                            tensor = Tensor(
                                tensor.shape, tensor.dtype, previous.axes or tensor.axes
                            )
                        elif previous.axes:
                            continue
                    inputs[edge] = Port(edge, tensor)
            for i, tensor in enumerate(work.outputs):
                edge = Edge(c.id, i)
                if edge in external:
                    outputs.append(Port(edge, tensor))
        interface = Interface(tuple(inputs.values()), tuple(outputs), numerical)
        return cls(name, tuple(c.id for c in members), interface, **kwargs)

    def _check(self):
        _required(self, "id")
        _calls(self.calls)
        if self.executions < 1:
            raise ValueError("executions must be positive")


@dataclass(frozen=True)
class KernelRef(_Node):
    """The kernel digest also covers provider revision, ABI, shape and options."""

    id: str
    digest: str
    provider: str

    def _check(self):
        _required(self, "id", "digest", "provider")


@dataclass(frozen=True)
class Binding(_Node):
    """One workload and its parameter assumptions, independent of occurrence names."""

    workload: str
    arguments: Tuple[str, ...]
    weight: Optional[str]
    outputs: Tuple[int, ...]

    @classmethod
    def for_task(cls, report, members, reuse):
        """Name inputs by first use. Internal edges name the producer and its port."""
        members = tuple(members)
        slots = {c.id: i for i, c in enumerate(members)}
        live = _live_edges(report, slots)
        inputs = {}

        def argument(edge):
            if edge.source in slots:
                return f"op{slots[edge.source]}.{edge.port}"
            index = inputs.setdefault(edge, len(inputs))
            if edge.source in report.constants:
                return f"constant{index}" if reuse else edge.source
            return f"input{index}"

        result = []
        for c in members:
            weight = c.weight.constant_id if c.weight else None
            result.append(
                cls(
                    c.workload_id,
                    tuple(argument(edge) for edge in c.arguments),
                    "constant" if weight and reuse else weight,
                    tuple(
                        i
                        for i in range(len(report.workloads[c.workload_id].outputs))
                        if Edge(c.id, i) in live
                    ),
                )
            )
        return tuple(result)


@dataclass(frozen=True)
class ConvLayout(_Node):
    """Activation and weight layouts with a separate physical output-channel encoding."""

    data: str
    kernel: str
    output: str
    encoding: str
    axes: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)

    def _check(self):
        _required(self, "data", "kernel", "output", "encoding")


@dataclass(frozen=True)
class ActivationLayout(_Node):
    """Physical view of an unblocked, channel-preserving operator."""

    source: str
    data: str
    index: int = 0

    @property
    def output(self):
        return self.data

    def _check(self):
        if {self.source, self.data} != {"NCHW", "NHWC"} or self.index not in (0, 1):
            raise ValueError("invalid activation layout")


@dataclass(frozen=True)
class Task(_Node):
    """One reusable measurement contract. The local ID is only a reference."""

    id: str
    bindings: Tuple[Binding, ...]
    execution: ExecutionPlan
    tir: str
    compute: str
    schedule: str
    abi: str
    space: str
    equality: str
    numerical: str
    kernel: Optional[KernelRef] = None
    layout: Optional[ConvLayout] = None
    packing: Optional[str] = None
    reuse_proof: Optional[str] = None
    options: Mapping[str, object] = field(default_factory=dict)
    disable_qnn_legalize: bool = False
    canonicalize: bool = True
    use_meta_schedule: bool = False
    scratch_bytes: int = 0
    private_bytes: int = 0
    launch_included: bool = True
    launch_us: Optional[float] = None
    activation: Optional[ActivationLayout] = field(default=None, metadata={"omit_none": True})

    @classmethod
    def bind(
        cls,
        assessment,
        name,
        calls,
        *,
        kernel_id=None,
        execution=None,
        resources=None,
        reuse_proof=None,
        **kwargs,
    ):
        """Freeze content by default. Cross-constant reuse requires explicit external evidence."""
        report, resolution = assessment.report, assessment.resolution
        bindings = Binding.for_task(report, _members(report, calls), bool(reuse_proof))
        kernel = family = None
        if kernel_id is not None:
            catalog = getattr(resolution.profile, "catalog", None)
            if catalog is None:
                raise ValueError("target has no kernel catalog")
            entry = catalog.get(kernel_id)
            kernel = KernelRef(entry.id, entry.digest, entry.implementation.provider)
            family = entry.family
        if resources is not None and execution is not None:
            raise ValueError("specify either an execution plan or resources")
        if execution is None:
            if resources is None:
                resources = Resources(resolution.runtime.mode, 1, 0)
            execution = plan_execution(
                resolution,
                threads=1,
                family=family,
                topology=resources.topology or None,
                pinning_supported=resources.pinning,
            )
        return cls(name, bindings, execution, kernel=kernel, reuse_proof=reuse_proof, **kwargs)

    @property
    def digest(self):
        values = self.to_dict()
        del values["id"]
        return _digest("task", values)

    def _check(self):
        _required(self, "id", "tir", "compute", "schedule", "abi", "space", "numerical")
        if self.activation and (self.kernel or self.layout or self.packing):
            raise ValueError("activation layout conflicts with a convolution or kernel contract")
        if not self.bindings:
            raise ValueError("task needs source bindings")
        if self.equality not in ("structural", "ignore-ndarray", "anchor-block"):
            raise ValueError("unknown module equality policy")
        for key in ("reuse_proof", "packing"):
            if getattr(self, key) is not None:
                _required(self, key)
        if min(self.scratch_bytes, self.private_bytes) < 0:
            raise ValueError("scratch and private storage must be nonnegative")
        if self.launch_us is not None and (self.launch_included or self.launch_us <= 0):
            raise ValueError("launch_us requires an excluded, positive launch cost")


@dataclass(frozen=True)
class Step(_Node):
    """Task invocations needed for one part of an alternative."""

    task: str
    calls: Tuple[str, ...]
    count: int = 1

    def _check(self):
        _required(self, "task")
        _calls(self.calls)
        if self.count < 1:
            raise ValueError("count must be positive")


@dataclass(frozen=True)
class Charge(_Node):
    """Boundary work per invocation. None denotes missing evidence unless already included."""

    id: str
    kind: str
    us: Optional[float]
    count: int = 1
    included: bool = False

    def _check(self):
        _required(self, "id")
        if self.kind not in ("conversion", "copy", "sync", "switch"):
            raise ValueError("unknown boundary kind")
        if self.count < 1:
            raise ValueError("count must be positive")
        if self.us is not None and (self.included or self.us <= 0):
            raise ValueError("expected a positive cost only for work outside the measurement")


@dataclass(frozen=True)
class Variant(_Node):
    """One complete implementation of a region, including its boundary costs."""

    id: str
    region: str
    interface: Interface
    steps: Tuple[Step, ...]
    priority: int = 0
    control: Optional[str] = None
    blocked: Tuple[str, ...] = ()
    charges: Tuple[Charge, ...] = ()
    packing_us: float = 0
    storage_bytes: int = 0
    equivalence: Optional[str] = None

    def _check(self):
        _required(self, "id", "region")
        if self.control is not None and self.control not in CONTROLS:
            raise ValueError("unknown control")
        if self.equivalence is not None:
            _required(self, "equivalence")
        if min(self.packing_us, self.storage_bytes) < 0:
            raise ValueError("one-time costs must be nonnegative")
        if not self.steps:
            raise ValueError("empty alternative")
        if not all(reason.strip() for reason in self.blocked):
            raise ValueError("blocked requires a reason")
        _unique((charge.id for charge in self.charges), "boundary charge")
        object.__setattr__(self, "charges", tuple(sorted(self.charges, key=lambda item: item.id)))
        object.__setattr__(self, "blocked", tuple(sorted(set(self.blocked))))


@dataclass(frozen=True)
class Study(_Document):
    """Disjoint, fixed-boundary comparisons. All shared charges are unconditional."""

    snapshot: Snapshot
    regions: Tuple[Region, ...]
    tasks: Tuple[Task, ...]
    variants: Tuple[Variant, ...]
    shared: Tuple[Charge, ...] = ()
    version: int = VERSION

    def _check(self):
        super()._check()
        for key in ("regions", "tasks", "variants", "shared"):
            items = getattr(self, key)
            _unique((x.id for x in items), key + " ID")
            object.__setattr__(self, key, tuple(sorted(items, key=lambda item: item.id)))
        if not self.regions:
            raise ValueError("expected at least one source region")
        regions = {r.id: r for r in self.regions}
        calls = set()
        for r in self.regions:
            if calls.intersection(r.calls):
                raise ValueError(f"region {r.id} overlaps another region")
            calls.update(r.calls)
        tasks = {t.id for t in self.tasks}
        _unique((t.digest for t in self.tasks), "task contract")
        shared = {edge.id for edge in self.shared}
        controls = set()
        alternatives = {}
        owners = {}
        for v in self.variants:
            if v.region not in regions:
                raise ValueError(f"{v.id} refers to unknown region {v.region}")
            if shared.intersection(edge.id for edge in v.charges):
                raise ValueError(f"{v.id} duplicates shared work")
            for edge in v.charges:
                if owners.setdefault(edge.id, v.region) != v.region:
                    raise ValueError(
                        f"{edge.id} occurs across regions. Share fixed work or group dependent alternatives"
                    )
            if v.control:
                if (v.region, v.control) in controls:
                    raise ValueError(f"duplicate {v.control} control for {v.region}")
                controls.add((v.region, v.control))
            parts = []
            for step in v.steps:
                if step.task not in tasks:
                    raise ValueError(f"unknown task {step.task}")
                parts.extend(step.calls)
            if sorted(parts) != sorted(regions[v.region].calls):
                raise ValueError(f"{v.id} must cover its region exactly once")
            key = (v.region, v.steps)
            previous = alternatives.setdefault(key, {})
            if previous and (
                v.control in previous
                or not v.equivalence
                or any(v.equivalence != proof for proof in previous.values())
            ):
                raise ValueError(f"duplicate alternative {v.id} without control equivalence")
            previous[v.control] = v.equivalence
        for r in self.regions:
            if r.fallback is not None and not any(
                v.id == r.fallback and v.region == r.id for v in self.variants
            ):
                raise ValueError(f"unknown fallback for {r.id}")

    def validate(self, assessment):
        """Check graph coverage, topological order and the actual external ports."""
        snap = self.snapshot
        current = Snapshot.capture(
            assessment,
            compiler=snap.compiler,
            toolchain=snap.toolchain,
            protocol=snap.protocol,
            resources=snap.resources,
        )
        for key in ("source", "target", "catalog"):
            if getattr(snap, key) != getattr(current, key):
                raise ValueError(f"stale {key} snapshot")
        report = assessment.report
        calls = {c.id: c for c in report.occurrences}
        if tuple((c.id, c.workload_id) for c in calls.values()) != tuple(
            (layer.occurrence_id, layer.workload_id) for layer in assessment.layers
        ):
            raise ValueError("assessment layers disagree with source")
        owners = {name: r.id for r in self.regions for name in r.calls}
        if set(owners) != set(calls):
            raise ValueError("uncovered or unknown source calls")
        dependencies = {}
        for r in self.regions:
            expected = Region.bind(assessment, r.id, r.calls, numerical=r.interface.numerical)
            if r.interface != expected.interface or r.calls != expected.calls:
                raise ValueError(f"incorrect source order or boundary for {r.id}")
            dependencies[r.id] = {
                owners[p.edge.source] for p in r.interface.inputs if p.edge.source in owners
            }
        try:
            TopologicalSorter(dependencies).prepare()
        except CycleError as error:
            raise ValueError("cycle in region dependencies") from error
        order = {name: index for index, name in enumerate(calls)}
        for v in self.variants:
            if any(tuple(sorted(s.calls, key=order.get)) != s.calls for s in v.steps):
                raise ValueError(f"{v.id} violates source order inside a step")
            position = {name: i for i, s in enumerate(v.steps) for name in s.calls}
            for name, index in position.items():
                if any(position.get(edge.source, -1) > index for edge in calls[name].arguments):
                    raise ValueError(f"{v.id} violates dataflow order at {name}")


@dataclass(frozen=True)
class Features(_Node):
    """Optional model evidence. Neither a feature matrix nor a score is a timing."""

    schema: str
    context: str
    catalog: str
    implementation: str
    extractor: str
    matrix: Optional[str] = None
    score: Optional[float] = None

    def _check(self):
        _required(self, "schema", "context", "catalog", "implementation", "extractor")
        if self.matrix is not None:
            _required(self, "matrix")


@dataclass(frozen=True)
class Trial(_Document):
    """One immutable observation with its full repeat vector and replay evidence."""

    id: str
    task: str
    task_digest: str
    snapshot: Snapshot
    context: str
    trace: Tuple[str, ...]
    placement: ExecutionPlan
    correct: bool
    replayed: bool
    launch_ok: bool
    unit: str
    samples: Tuple[Optional[float], ...]
    features: Optional[Features] = None
    compile_us: float = 0
    tuning_us: float = 0
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "id", "task", "task_digest", "context", "unit")
        if self.unit not in ("s", "ms", "us", "ns"):
            raise ValueError(f"unknown time unit {self.unit!r}")
        if min(self.compile_us, self.tuning_us) < 0:
            raise ValueError("trial effort must be nonnegative")
