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

"""Frozen, explicitly synthetic execution descriptions and numerical references."""

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np
from tvm.flex.intrin.harness import _Guarded
from tvm.flex.workload.weights import constant_id
from ..records import valid_durations_us
from ..model import _Document, _Node, Snapshot, VERSION, _digest, _required, _unique


@dataclass(frozen=True)
class Protocol(_Document):
    """Simulated durations only. A host invocation checks correctness without a timer."""

    oracle: str = "independent-reference-v1"
    rtol: float = 1e-5
    atol: float = 1e-6
    flags: Tuple[str, ...] = ()
    boundary: str = "scheduled-call"
    unit: str = "s"
    warmup: int = 0
    repeats: int = 2
    number: int = 1
    workers: int = 1
    verified_workers: Optional[int] = None
    timer_resolution_ns: Optional[int] = None
    max_polls: int = 8
    build_timeout_s: int = 60
    run_timeout_s: int = 30
    max_workspace_bytes: Optional[int] = None
    max_argument_bytes: Optional[int] = None
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "oracle")
        if self.atol < 0 or self.rtol < 0:
            raise ValueError("negative floating point tolerance")
        if self.boundary != "scheduled-call" or self.unit != "s" or self.warmup != 0:
            raise ValueError("expected simulated seconds per scheduled call with no warmup")
        if self.workers != 1 or self.verified_workers is not None:
            raise ValueError(
                "only one requested worker and unknown physical placement are supported"
            )
        if self.timer_resolution_ns is not None and self.timer_resolution_ns <= 0:
            raise ValueError("expected positive timer resolution or unknown")
        if min(self.build_timeout_s, self.run_timeout_s) < 1:
            raise ValueError("need positive worker timeout bounds")
        if min(self.repeats, self.number, self.max_polls) < 1:
            raise ValueError("need positive repetition and polling limits")
        if any(
            n is not None and n < 0 for n in (self.max_workspace_bytes, self.max_argument_bytes)
        ):
            raise ValueError("negative memory limit")
        # These options go only to the host C compiler or linker. Never
        # accept arbitrary output paths, response files or loaded plugins.
        allowed = {"-O0", "-O1", "-O2", "-O3", "-Os", "-fno-strict-aliasing", "-fno-tree-vectorize"}
        if any(flag not in allowed for flag in self.flags):
            raise ValueError("unsupported host compiler flag")


@dataclass(frozen=True)
class Simulation(_Document):
    """Caller-supplied synthetic samples and effort. Faults exercise mocked transport."""

    samples: Tuple[float, ...]
    compile_us: float = 0
    run_us: float = 0
    wall_us: Optional[float] = None
    fault: Optional[str] = None
    version: int = VERSION

    def _check(self):
        super()._check()
        if not self.samples or len(tuple(valid_durations_us(self.samples, "s"))) != len(
            self.samples
        ):
            raise ValueError("expected finite positive samples")
        if min(self.compile_us, self.run_us, self.wall_us or 0) < 0:
            raise ValueError("negative simulated effort")
        if self.fault not in (None, "build", "launch", "timeout", "transport", "cancel"):
            raise ValueError("unknown simulated failure")


@dataclass(frozen=True)
class Tensor(_Node):
    shape: Tuple[int, ...]
    dtype: str
    content: str

    @classmethod
    def capture(cls, value):
        return cls(value.shape, value.dtype.name, constant_id(value))

    def _check(self):
        _required(self, "content")
        if self.dtype not in ("int8", "uint8", "int32", "float32") or any(
            d <= 0 for d in self.shape
        ):
            raise ValueError("unsupported tensor shape or dtype")


def freeze(value):
    """Take a contiguous, immutable snapshot independent of the caller's allocation."""
    array = np.asarray(value)
    if (
        not array.size
        or array.dtype.name not in ("int8", "uint8", "int32", "float32")
        or not array.dtype.isnative
    ):
        raise ValueError("unsupported tensor shape or dtype")
    if not np.isfinite(array).all():
        raise ValueError("reference tensors must be finite")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class Signature(_Node):
    inputs: Tuple[Tensor, ...]
    outputs: Tuple[Tensor, ...]


@dataclass(frozen=True, eq=False)
class Case:
    """Physical arguments and independent reference outputs of one task."""

    inputs: Tuple[np.ndarray, ...]
    outputs: Tuple[np.ndarray, ...]

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(map(freeze, self.inputs)))
        object.__setattr__(self, "outputs", tuple(map(freeze, self.outputs)))
        if not self.outputs:
            raise ValueError("expected at least one output")

    @property
    def signature(self):
        return Signature(
            tuple(map(Tensor.capture, self.inputs)), tuple(map(Tensor.capture, self.outputs))
        )


@dataclass(frozen=True)
class Import(_Node):
    id: str
    provider: str
    revision: int
    kernel: str
    symbol: str
    integrity: str


@dataclass(frozen=True)
class Contract(_Document):
    """Program and data identity before applying a space policy, budget or fitting a model."""

    protocol: Protocol
    snapshot: Snapshot
    source: str
    study: str
    target: str
    executor: Mapping[str, object]
    runtime: Mapping[str, object]
    host: Mapping[str, str]
    inputs: Mapping[str, Tensor]
    outputs: Tuple[Tensor, ...]
    cases: Mapping[str, Signature]
    kernels: Tuple[Import, ...]
    namespace: str = "synthetic"
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "source", "study", "target")
        if self.namespace != "synthetic":
            raise ValueError("only synthetic protocols are available")
        _unique((k.id for k in self.kernels), "kernel")
        if self.snapshot.resources.workers != self.protocol.workers:
            raise ValueError("worker count disagrees with snapshot")

    @property
    def key(self):
        return self.namespace + "." + _digest("validation.contract", self)


@dataclass(frozen=True)
class Check(_Node):
    """The first failed numerical or storage check, with no duration attached."""

    reason: Optional[str] = None
    index: Optional[int] = None

    @property
    def ok(self):
        return self.reason is None


def compare(expected, received, protocol):
    if len(received) != len(expected):
        return Check("output_count")
    for i, (wanted, actual) in enumerate(zip(expected, received)):
        if wanted.shape != actual.shape or wanted.dtype != actual.dtype:
            return Check("output_type", i)
        if not np.isfinite(actual).all():
            return Check("nonfinite", i)
        if wanted.dtype == np.float32:
            same = np.allclose(actual, wanted, rtol=protocol.rtol, atol=protocol.atol)
        else:
            same = np.array_equal(actual, wanted)
        if not same:
            return Check("output_mismatch", i)
    return Check()


def check(case, invoke, *, protocol=Protocol()):
    """Run exactly once with distinct aligned, guarded allocations, without timing."""

    def poison(value):
        if value.dtype == np.float32:
            return np.full_like(value, np.nan)
        return np.bitwise_not(value)

    inputs = [_Guarded(x) for x in case.inputs]
    outputs = [_Guarded(poison(y)) for y in case.outputs]
    buffers = inputs + outputs
    invoke(*(buf.view for buf in buffers))
    for i, buf in enumerate(buffers):
        try:
            buf.verify()
        except AssertionError:
            return Check("guard_modified", i)
    for i, (wanted, buffer) in enumerate(zip(case.inputs, inputs)):
        if wanted.tobytes() != buffer.view.tobytes():
            return Check("input_modified", i)
    return compare(case.outputs, [b.view for b in outputs], protocol)
