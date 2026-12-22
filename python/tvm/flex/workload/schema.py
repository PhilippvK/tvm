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

"""Versioned, immutable descriptions of logical workloads and their graph occurrences."""

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Optional, Tuple, Union, get_args, get_origin


VERSION = 1
Dim = Union[int, str, None]


def _encode(obj):
    if isinstance(obj, _Node):
        return {f.name: _encode(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {k: _encode(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_encode(v) for v in obj]
    return obj


def canonical_json(obj):
    """Use one representation for persistent reports and content identifiers."""
    return json.dumps(_encode(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _convert(value, expected, path):
    """Check declared fields recursively and freeze JSON containers."""
    if expected is object:
        if isinstance(value, Mapping):
            expected = Mapping[str, object]
        elif isinstance(value, (list, tuple)):
            expected = Tuple[object, ...]
        elif type(value) in (str, int, bool, float, type(None)):
            expected = type(value)
        else:
            raise ValueError(f"{path} must be a JSON value")
    origin = get_origin(expected)
    if origin is Union:
        types = get_args(expected)
        if value is None and type(None) in types:
            return None
        options = [item for item in types if item is not type(None)]
        if len(options) == 1:
            return _convert(value, options[0], path)
        if isinstance(value, (tuple, list)):
            for kind in options:
                if get_origin(kind) is tuple:
                    return _convert(value, kind, path)
        if type(value) not in options:
            raise ValueError(f"{path} has an invalid type")
        return value
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path} must be an array")
        element = get_args(expected)[0]
        return tuple(_convert(v, element, f"{path}[{i}]") for i, v in enumerate(value))
    if origin is Mapping:
        if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
            raise ValueError(f"{path} must have string keys")
        item = get_args(expected)[1]
        return MappingProxyType({k: _convert(v, item, f"{path}.{k}") for k, v in value.items()})
    if issubclass(expected, _Node):
        if isinstance(value, expected):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"{path} must be an object")
        names = {f.name for f in fields(expected)}
        unknown = set(value) - names
        if unknown:
            raise ValueError(f"{path} has unknown fields {sorted(unknown)}")
        for f in fields(expected):
            if f.default is MISSING and f.default_factory is MISSING and f.name not in value:
                raise ValueError(f"{path}.{f.name} is required")
        try:
            return expected(**value)
        except ValueError as err:
            raise ValueError(f"{path}.{err}") from err
    if expected is float and type(value) is int:
        value = float(value)
    if type(value) is not expected:
        raise ValueError(f"{path} must be {expected.__name__}")
    if expected is float and not math.isfinite(value):
        raise ValueError(f"{path} must be finite")
    return value


class _Node:
    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, _convert(getattr(self, f.name), f.type, f.name))
        self._check()

    def _check(self):
        pass

    def to_dict(self):
        """Return a detached JSON-compatible copy."""
        return _encode(self)

    def to_json(self):
        return canonical_json(self)


def _dimension(dim, field_name):
    if isinstance(dim, str) and not re.fullmatch("d[0-9]+", dim):
        raise ValueError(f"{field_name} has unknown symbolic dimension {dim!r}")
    if isinstance(dim, int) and dim < 0:
        raise ValueError(f"{field_name} has a negative dimension")


@dataclass(frozen=True)
class Tensor(_Node):
    """Physical shape and dtype. Unknown dimensions are null, shared symbols are d0, d1, ..."""

    shape: Tuple[Dim, ...]
    dtype: str
    axes: Tuple[str, ...] = ()
    logical_dtype: Optional[str] = None

    def _check(self):
        if not re.fullmatch(r"(?:bool|bfloat16|(?:u?int|float)(?:1|4|8|16|32|64))", self.dtype):
            raise ValueError(f"dtype {self.dtype!r} is unsupported")
        for dim in self.shape:
            _dimension(dim, "shape")
        if self.axes and (
            len(self.axes) != len(self.shape)
            or len(set(self.axes)) != len(self.axes)
            or not all(self.axes)
        ):
            raise ValueError("axes must name every axis exactly once")
        if self.logical_dtype is None:
            object.__setattr__(self, "logical_dtype", self.dtype)
        if self.logical_dtype not in (self.dtype, "real"):
            raise ValueError("logical_dtype must be the storage type or real")


@dataclass(frozen=True)
class Edge(_Node):
    """Reference to one flattened output port of an input, constant, or earlier call."""

    source: str
    port: int = 0

    def _check(self):
        if not self.source or self.port < 0:
            raise ValueError("source and nonnegative port are required")


@dataclass(frozen=True)
class Input(_Node):
    id: str
    name: str
    outputs: Tuple[Tensor, ...]


@dataclass(frozen=True)
class Arithmetic(_Node):
    """Nominal counts for the core operation. One MAC is a multiply and an add."""

    output_elements: Optional[int]
    macs: Optional[int]
    adds: Optional[int]
    comparisons: Optional[int]
    divisions: Optional[int]
    multiplies: Optional[int] = 0

    def _check(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None and value < 0:
                raise ValueError(f"{f.name} must be nonnegative")


@dataclass(frozen=True)
class Gemm(_Node):
    """One M by N product with contraction K per independent group."""

    groups: int
    m: Optional[int]
    n: Optional[int]
    k: Optional[int]

    def _check(self):
        if self.groups < 1:
            raise ValueError("groups must be positive")
        for name in ("m", "n", "k"):
            _dimension(getattr(self, name), name)


@dataclass(frozen=True)
class Accumulator(_Node):
    """Conservative bounds on the sum of products before any bias or rescaling."""

    dtype: str
    lower: Optional[int] = None
    upper: Optional[int] = None
    fits: Optional[bool] = None

    def _check(self):
        if self.lower is None and self.upper is None and self.fits is None:
            return
        if self.lower is None or self.upper is None or self.lower > self.upper:
            raise ValueError("accumulator bounds are inconsistent")
        low, high = integer_range(self.dtype)
        if self.fits != (low <= self.lower and self.upper <= high):
            raise ValueError("fits disagrees with accumulator bounds")


def integer_range(dtype):
    match = re.fullmatch(r"(u?)int(4|8|16|32|64)", dtype)
    if not match:
        raise ValueError(f"dtype {dtype} must be integral")
    bits = int(match[2])
    if match[1]:
        return 0, (1 << bits) - 1
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


@dataclass(frozen=True)
class Quantization(_Node):
    """Affine storage parameters. Index -1 denotes the result. Null means dynamic."""

    role: str
    index: int
    dtype: str
    scale: Optional[Tuple[float, ...]]
    zero_point: Optional[Tuple[int, ...]]
    # Split channels, e.g. C * multiplier in a depthwise HWOI kernel.
    axis: Optional[Union[int, Tuple[int, ...]]] = None

    def _check(self):
        if self.index < -1:
            raise ValueError("index must refer to an input or the output")
        if self.scale is not None and (not self.scale or any(v <= 0 for v in self.scale)):
            raise ValueError("scale must be strictly positive")
        lo, hi = integer_range(self.dtype)
        if self.zero_point is not None and (
            not self.zero_point or any(not lo <= v <= hi for v in self.zero_point)
        ):
            raise ValueError("zero_point is outside the storage range")
        sizes = {len(v) for v in (self.scale, self.zero_point) if v and len(v) > 1}
        if len(sizes) > 1:
            raise ValueError("scale and zero_point lengths must agree")
        if isinstance(self.axis, tuple) and (
            len(self.axis) < 2 or len(set(self.axis)) != len(self.axis)
        ):
            raise ValueError("axis must contain distinct channel dimensions")
        if sizes and self.axis is None:
            raise ValueError("axis is required for per-axis quantization")


@dataclass(frozen=True)
class Workload(_Node):
    """One reusable signature. No call names, source locations or weight payloads."""

    op: str
    inputs: Tuple[Tensor, ...]
    outputs: Tuple[Tensor, ...]
    arithmetic: Arithmetic
    attributes: Mapping[str, object] = field(default_factory=dict)
    reduction: Mapping[str, Dim] = field(default_factory=dict)
    gemm: Optional[Gemm] = None
    accumulator: Optional[Accumulator] = None
    quantization: Tuple[Quantization, ...] = ()
    supported: bool = True

    @property
    def id(self):
        key = canonical_json({"version": VERSION, "workload": self})
        return "w-" + hashlib.sha256(key.encode()).hexdigest()

    def _check(self):
        if not self.op or not self.outputs:
            raise ValueError("op and outputs are required")
        for name, dim in self.reduction.items():
            _dimension(dim, f"reduction.{name}")
        for q in self.quantization:
            if q.index >= len(self.inputs):
                raise ValueError("quantization index is out of range")
            tensor = self.outputs[0] if q.index == -1 else self.inputs[q.index]
            if q.dtype != tensor.dtype:
                raise ValueError("quantization dtype disagrees with its tensor")
            if q.axis is not None:
                axes = q.axis if isinstance(q.axis, tuple) else (q.axis,)
                if not all(0 <= i < len(tensor.shape) for i in axes):
                    raise ValueError("quantization axis is out of range")
                dims = tuple(tensor.shape[i] for i in axes)
                extent = math.prod(dims) if all(isinstance(d, int) for d in dims) else None
                for vector in (q.scale, q.zero_point):
                    if vector and isinstance(extent, int) and len(vector) not in (1, extent):
                        raise ValueError("quantization axis extent disagrees with parameters")


@dataclass(frozen=True)
class Candidate(_Node):
    """Byte costs beyond the common tensor shape and dtype descriptor."""

    encoding: str
    eligible: bool
    value_bytes: int
    index_bytes: int
    metadata_bytes: int
    padding_bits: int
    reason: str

    stored_bytes: Optional[int] = None

    def _check(self):
        size = self.value_bytes + self.index_bytes + self.metadata_bytes if self.eligible else None
        if self.stored_bytes is not None and self.stored_bytes != size:
            raise ValueError("stored_bytes disagrees with the encoding sizes")
        object.__setattr__(self, "stored_bytes", size)
        if self.padding_bits > 7:
            raise ValueError("padding_bits must describe the final byte")
        if min(self.value_bytes, self.index_bytes, self.metadata_bytes, self.padding_bits) < 0:
            raise ValueError("negative encoding size")
        if not self.eligible and not self.reason:
            raise ValueError("reason is required for an ineligible encoding")


@dataclass(frozen=True)
class WeightAnalysis(_Node):
    elements: int
    raw_bytes: int
    cardinality: int
    literal_zeros: int
    real_zeros: Optional[int]
    minimum: Optional[float]
    maximum: Optional[float]
    candidates: Tuple[Candidate, ...]

    def _check(self):
        for name in ("cardinality", "literal_zeros", "real_zeros"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= self.elements:
                raise ValueError(f"{name} must lie within the tensor size")
        if (self.minimum is None) != (self.maximum is None) or (
            self.minimum is not None and self.minimum > self.maximum
        ):
            raise ValueError("minimum and maximum are inconsistent")
        if self.raw_bytes < 0 or self.elements < 0:
            raise ValueError("negative tensor size")


@dataclass(frozen=True)
class Weight(_Node):
    constant_id: str
    analysis: WeightAnalysis


@dataclass(frozen=True)
class Occurrence(_Node):
    id: str
    operator: str
    workload_id: str
    arguments: Tuple[Edge, ...]
    weight: Optional[Weight] = None
    source_name: Optional[str] = None


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class Report(_Node):
    """A topologically ordered, versioned dataflow graph with shared workloads."""

    inputs: Tuple[Input, ...]
    occurrences: Tuple[Occurrence, ...]
    workloads: Mapping[str, Workload]
    outputs: Tuple[Edge, ...]
    constants: Mapping[str, Tensor] = field(default_factory=dict)
    warnings: Tuple[str, ...] = ()
    source_format: str = "relay"
    tflite_double_rounding: bool = False
    version: int = VERSION

    @classmethod
    def from_json(cls, text):
        raw = json.loads(text, object_pairs_hook=_unique_pairs)
        if not isinstance(raw, dict) or "version" not in raw:
            raise ValueError("version is required")
        return _convert(raw, cls, "report")

    def _check(self):
        if self.version != VERSION:
            raise ValueError(f"version {self.version} is unsupported")
        if not self.outputs:
            raise ValueError("outputs must be nonempty")
        available = {}
        for i, arg in enumerate(self.inputs):
            if arg.id != f"arg{i}" or not arg.outputs:
                raise ValueError(f"inputs[{i}].id or outputs are invalid")
            available[arg.id] = arg.outputs
        for key, tensor in self.constants.items():
            if not re.fullmatch("c-[0-9a-f]{64}", key):
                raise ValueError(f"constants key {key!r} is not a content identifier")
            available[key] = (tensor,)
        for key, workload in self.workloads.items():
            if key != workload.id:
                raise ValueError(f"workloads key {key!r} disagrees with the description")

        def resolve(edge):
            if edge.source not in available:
                raise ValueError(f"source {edge.source!r} is missing or not earlier in the graph")
            if edge.port >= len(available[edge.source]):
                raise ValueError(f"port {edge.port} is out of range for {edge.source}")
            return available[edge.source][edge.port]

        for i, call in enumerate(self.occurrences):
            if call.id != f"call{i}":
                raise ValueError(f"occurrences[{i}].id is invalid")
            if call.workload_id not in self.workloads:
                raise ValueError(f"workload_id {call.workload_id!r} is unknown")
            work = self.workloads[call.workload_id]
            if len(work.inputs) != len(call.arguments):
                raise ValueError(f"arguments of {call.id} have the wrong length")
            for edge, tensor in zip(call.arguments, work.inputs):
                source = resolve(edge)
                if (source.dtype, source.shape) != (tensor.dtype, tensor.shape):
                    raise ValueError(
                        f"source {edge.source} shape or dtype disagrees with {call.id}"
                    )
            if call.weight:
                key = call.weight.constant_id
                if key not in self.constants:
                    raise ValueError(f"constant_id is missing for {call.id}")
                if (
                    work.op not in ("dense", "conv2d", "depthwise_conv2d")
                    or len(call.arguments) < 2
                ):
                    raise ValueError(f"weight is unexpected for {call.id}")
                source = call.arguments[1].source
                if source in self.constants and source != key:
                    raise ValueError(f"constant_id disagrees with the weight of {call.id}")
                tensor = self.constants[key]
                if not all(isinstance(dim, int) for dim in tensor.shape):
                    raise ValueError(f"weight shape must be static for {call.id}")
                count = math.prod(tensor.shape)
                if call.weight.analysis.elements != count:
                    raise ValueError(f"weight elements disagree with the shape for {call.id}")
                width = re.search(r"[0-9]+$", tensor.dtype)
                itemsize = max(1, int(width.group()) // 8) if width else 1
                if call.weight.analysis.raw_bytes != count * itemsize:
                    raise ValueError(
                        f"weight raw_bytes disagree with shape and dtype for {call.id}"
                    )
            available[call.id] = work.outputs
        for edge in self.outputs:
            resolve(edge)
        if set(self.workloads) != {call.workload_id for call in self.occurrences}:
            raise ValueError("workloads must each have an occurrence")
