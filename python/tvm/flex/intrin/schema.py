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

"""Versioned contracts for operation semantics, lane mapping and external call boundaries."""

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Optional, Tuple

from .._schema import _Node, _convert, _unique_pairs

VERSION = 1


class Record(_Node):
    """Use a type tag so distinct kinds of records cannot share a content identity."""

    @property
    def digest(self):
        tagged = f"{type(self).__name__}.v{VERSION}\n{self.to_json()}"
        return hashlib.sha256(tagged.encode()).hexdigest()

    @classmethod
    def from_json(cls, text):
        data = json.loads(text, object_pairs_hook=_unique_pairs)
        if "version" in cls.__annotations__ and (
            not isinstance(data, dict) or "version" not in data
        ):
            raise ValueError(f"{cls.__name__} version is required")
        return _convert(data, cls, cls.__name__)


def identifier(value, key):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise ValueError(f"invalid {key} {value!r}")


def _choices(values, allowed, field):
    if not values or len(set(values)) != len(values) or set(values).difference(allowed):
        raise ValueError(f"invalid {field} {values}")


@dataclass(frozen=True)
class Operation(Record):
    """M rows by N outputs, with a reduction of length K over storage codes."""

    kind: str
    m: int
    n: int
    k: int
    lhs: str
    rhs: str
    accumulator: str
    reduction: str

    def _check(self):
        if min(self.m, self.n, self.k) <= 0:
            raise ValueError("tile dimensions must be positive")
        if self.kind not in ("dot", "multi_dot", "gemv", "gemm"):
            raise ValueError(f"unknown operation kind {self.kind}")
        if self.kind == "dot" and (self.m, self.n) != (1, 1):
            raise ValueError("dot requires one output")
        if self.kind == "multi_dot" and (self.m != 1 or self.n < 2):
            raise ValueError("multi_dot requires multiple lanes in one row")
        if self.kind == "gemv" and min(self.m, self.n) != 1:
            raise ValueError("gemv requires a vector")
        ints = ("int8", "uint8", "int16", "uint16")
        if not (
            (self.lhs in ints and self.rhs in ints and self.accumulator == "int32")
            or self.lhs == self.rhs == self.accumulator == "float32"
        ):
            raise ValueError("incompatible contraction dtypes")
        if self.reduction not in ("initialize", "update"):
            raise ValueError("specify initialize or update reduction semantics")


@dataclass(frozen=True)
class Layout(Record):
    """Axes within a physical tile. NK stores one contiguous K vector per output."""

    lhs_order: str = "mk"
    rhs_order: str = "nk"
    lane_order: str = "mn"
    interleave: int = 1
    strides: str = "contiguous"
    tails: str = "reject"

    def _check(self):
        for axes, labels in (
            (self.lhs_order, "mk"),
            (self.rhs_order, "nk"),
            (self.lane_order, "mn"),
        ):
            if sorted(axes) != sorted(labels):
                raise ValueError(f"invalid axis order {axes}")
        if self.interleave < 1:
            raise ValueError("interleave must be positive")
        if self.strides not in ("contiguous", "strided"):
            raise ValueError("invalid stride constraint")
        if self.tails not in ("reject", "masked", "padded"):
            raise ValueError("invalid tails policy")


@dataclass(frozen=True)
class Instruction(Record):
    """Operation plus physical layout and optional exact widening inside the kernel."""

    op: Operation
    layout: Layout = Layout()
    lane_dtype: Optional[str] = None

    def _check(self):
        if self.op.k % self.layout.interleave:
            raise ValueError("interleave must divide K")
        if self.lane_dtype is not None and not (
            self.lane_dtype == self.op.lhs == self.op.rhs
            or (
                self.lane_dtype == "int16"
                and {self.op.lhs, self.op.rhs} <= {"int8", "uint8", "int16"}
            )
        ):
            raise ValueError("lane conversion must represent both input ranges exactly")


@dataclass(frozen=True)
class ABI(Record):
    """A and B are read-only tile pointers. The accumulator is a scalar or an in/out pointer."""

    lhs: str
    rhs: str
    accumulator: str
    passing: str = "value"
    returns: str = "value"
    order: Tuple[str, ...] = ("a", "b", "acc")
    noalias: bool = False

    def _check(self):
        # Matrix updates receive both element strides. Full reductions
        # receive the length of K instead of the input stride.
        if self.order in (("a", "b", "acc", "lda", "ldc"), ("a", "b", "acc", "k", "ldc")):
            if self.passing != "pointer":
                raise ValueError("matrix strides require an accumulator pointer")
        elif sorted(self.order) != ["a", "acc", "b"]:
            raise ValueError("argument order must enumerate a, b and acc once")
        if (self.passing, self.returns) not in (("value", "value"), ("pointer", "void")):
            raise ValueError("incompatible accumulator passing and return type")
        if self.noalias:
            raise ValueError("a noalias guarantee requires an independent alias proof")


@dataclass(frozen=True)
class Requirements(Record):
    """Compiler, instruction and resource assumptions of a concrete implementation."""

    kinds: Tuple[str, ...] = ("c", "llvm")
    runtimes: Tuple[str, ...] = ("cpp", "crt")
    extensions: Tuple[str, ...] = ()
    alignment: int = 1
    scope: str = "global"
    workspace: int = 0

    def _check(self):
        _choices(self.kinds, ("c", "llvm"), "backend")
        _choices(self.runtimes, ("cpp", "crt"), "runtime")
        if len(set(self.extensions)) != len(self.extensions):
            raise ValueError("duplicate extension")
        for ext in self.extensions:
            identifier(ext, "extension")
        identifier(self.scope, "memory scope")
        if self.alignment <= 0 or self.alignment & (self.alignment - 1):
            raise ValueError("alignment must be a positive power of two")
        if self.workspace < 0:
            raise ValueError("workspace must be nonnegative")


@dataclass(frozen=True)
class ResidualKernel(Record):
    """Data-only tile for a two-input, signed, independently rescaled residual.

    The provider ID is resolved by the caller. A profile cannot supply executable
    code. Both read operands and the result are contiguous and may be unaligned.
    """

    id: str
    family: str
    provider: str
    lanes: int
    requirements: Requirements = Requirements(kinds=("c",), runtimes=("crt",))
    operation: str = "quantized_add"
    dtype: str = "int8"
    rounding: str = "tflite_double"
    abi: str = "c_ptr_ptr_out"

    def _check(self):
        for field in ("id", "family", "provider"):
            identifier(getattr(self, field), field)
        if self.lanes <= 1 or self.lanes > 2 ** 31 - 1:
            raise ValueError("invalid residual tile width")
        if (self.operation, self.dtype, self.rounding, self.abi) != (
            "quantized_add",
            "int8",
            "tflite_double",
            "c_ptr_ptr_out",
        ):
            raise ValueError("unsupported residual operation or ABI")


@dataclass(frozen=True)
class PIELoop(Record):
    """Elements per explicit loop body and the caller's opt-in HW loop budget."""

    mode: str
    body: int
    limit: Optional[int] = None

    def _check(self):
        if self.body not in (32, 64, 128, 256, 512):
            raise ValueError("PIE body must contain 32, 64, 128, 256 or 512 elements")
        if self.mode == "sw":
            if self.limit is not None:
                raise ValueError("software loops have no HW iteration limit")
        elif self.mode != "hw" or self.limit is None or not 1 <= self.limit <= 4095:
            raise ValueError("hardware loops require an explicit iteration limit of 1..4095")


@dataclass(frozen=True)
class Codegen(Record):
    """Requested C source generation and Clang loop hints. Zero leaves a hint unspecified."""

    inline: str = "default"
    unroll: int = 0
    vectorize: int = 0
    interleave: int = 0
    explicit_unroll: bool = False
    # Number of output row panels sharing one packed weight panel.
    row_group: Optional[int] = field(default=None, metadata={"omit_none": True})
    pie: Optional[PIELoop] = field(default=None, metadata={"omit_none": True})

    def _check(self):
        if self.row_group is not None and self.row_group < 1:
            raise ValueError("row_group must be positive")
        if self.inline not in ("default", "always", "never"):
            raise ValueError("invalid inline mode")
        for v in (self.unroll, self.vectorize, self.interleave):
            if v < 0 or v > 1024:
                raise ValueError("loop hints must be between 0 and 1024")
        if self.explicit_unroll and any((self.unroll, self.vectorize, self.interleave)):
            raise ValueError("explicit unroll removes the loop required for compiler hints")


@dataclass(frozen=True)
class Implementation(Record):
    """A versioned built-in provider ID. Manifests never contain executable Python."""

    mode: str
    provider: str
    revision: int = 1

    def _check(self):
        if self.mode not in ("fixed", "pair", "kernel"):
            raise ValueError("implementation mode must be fixed, pair or kernel")
        identifier(self.provider, "provider")
        if self.revision < 1:
            raise ValueError("implementation revision must be positive")


@dataclass(frozen=True)
class Kernel(Record):
    """One compatible pairing of a mathematical instruction with a callable artifact."""

    id: str
    family: str
    instruction: Instruction
    abi: ABI
    implementation: Implementation
    requirements: Requirements = Requirements()
    options: Codegen = Codegen()
    priority: int = 0
    version: int = VERSION
    object_sha256: Optional[str] = field(default=None, metadata={"omit_none": True})

    def _check(self):
        if self.version != VERSION:
            raise ValueError(f"unsupported kernel version {self.version}")
        identifier(self.id, "id")
        if self.implementation.provider == "x60_import_v1":
            if not self.object_sha256 or not re.fullmatch(r"[0-9a-f]{64}", self.object_sha256):
                raise ValueError("imported X60 kernel requires an object digest")
        elif self.object_sha256 is not None:
            raise ValueError("unexpected object digest for this provider")
        identifier(self.family, "family")
        op = self.instruction.op
        if (op.lhs, op.rhs, op.accumulator) != (self.abi.lhs, self.abi.rhs, self.abi.accumulator):
            raise ValueError("ABI storage types disagree with instruction")
        if self.abi.passing == "value" and op.m * op.n != 1:
            raise ValueError("only a scalar output can use the value-return ABI")
