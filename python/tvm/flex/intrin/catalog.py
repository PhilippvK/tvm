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

"""Small, immutable intrinsic catalogs. Lookups never load code or populate TVM registries."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Optional, Tuple

from .schema import (
    ABI,
    VERSION,
    Codegen,
    Implementation,
    Instruction,
    Kernel,
    Layout,
    Operation,
    Record,
    Requirements,
    ResidualKernel,
    Transform,
)


# Code providers are selected by these data-only IDs. Only the lowering path
# imports the generators. Adding a provider requires a reviewed implementation.
_PROVIDERS = frozenset(
    (
        Implementation("fixed", "dot_i8_v1"),
        Implementation("kernel", "dot_i8_loop_v1"),
        Implementation("kernel", "pie_dot_i8_v1"),
        Implementation("kernel", "pie_dot_i8_loop_v1"),
        Implementation("pair", "pie_qacc_i8_v1"),
        Implementation("pair", "multi_i8_v1"),
        Implementation("kernel", "dot_f32_v1"),
        Implementation("kernel", "arm_smlad_v1"),
        Implementation("kernel", "rvv_multi_i8_v1"),
        Implementation("kernel", "ime1_gemm_i8_v1"),
        Implementation("kernel", "x60_panel_v1"),
        Implementation("kernel", "x60_import_v1"),
    )
)


@dataclass(frozen=True)
class Catalog(Record):
    """IDs are unique and ordering is canonical, independent of manifest insertion order."""

    entries: Tuple[Kernel, ...] = ()
    version: int = VERSION
    residuals: Optional[Tuple[ResidualKernel, ...]] = field(
        default=None, metadata={"omit_none": True}
    )
    transforms: Optional[Tuple[Transform, ...]] = field(default=None, metadata={"omit_none": True})

    def _check(self):
        if self.version != VERSION:
            raise ValueError(f"unsupported catalog version {self.version}")
        by_id = {}
        for entry in self.entries:
            if entry.leaf is not None:
                if any(entry.implementation.provider == impl.provider for impl in _PROVIDERS):
                    raise ValueError("a leaf cannot override a builtin provider")
                if not entry.leaf.identity:
                    raise ValueError("unbound external kernel")
            elif entry.implementation not in _PROVIDERS:
                raise ValueError(f"unknown provider, mode or revision for {entry.id}")
            if by_id.setdefault(entry.id, entry) != entry:
                raise ValueError(f"conflicting catalog entries for {entry.id}")
        object.__setattr__(self, "entries", tuple(by_id[k] for k in sorted(by_id)))
        adds = {}
        for entry in self.residuals or ():
            if entry.id in by_id or adds.setdefault(entry.id, entry) != entry:
                raise ValueError(f"conflicting catalog entries for {entry.id}")
        object.__setattr__(self, "residuals", tuple(adds[k] for k in sorted(adds)) or None)

        transforms = {}
        for stage in self.transforms or ():
            if (
                not stage.identity
                or stage.id in by_id
                or stage.id in adds
                or transforms.setdefault(stage.id, stage) != stage
            ):
                raise ValueError(f"unbound or conflicting transform {stage.id}")
        object.__setattr__(
            self, "transforms", tuple(transforms[k] for k in sorted(transforms)) or None
        )

    def merge(self, other):
        """Combine two catalogs without shadowing a different definition."""
        return Catalog(
            self.entries + other.entries,
            transforms=(self.transforms or ()) + (other.transforms or ()),
            residuals=(self.residuals or ()) + (other.residuals or ()),
        )

    def get(self, entry_id):
        """Resolve exactly one entry by ID."""
        try:
            return _index(self)["id", entry_id][0]
        except KeyError:
            raise ValueError(f"unknown kernel {entry_id!r}") from None

    def find(self, *, family=None, kind=None, dtypes=None):
        """Find by family, operation kind or ordered (A, B, accumulator) storage types."""
        filters = (
            ("family", family),
            ("kind", kind),
            ("dtypes", tuple(dtypes) if dtypes else None),
        )
        selected = [_index(self).get((k, v), ()) for k, v in filters if v is not None]
        if not selected:
            return self.entries
        return tuple(e for e in min(selected, key=len) if all(e in matches for matches in selected))


@lru_cache(maxsize=32)
def _index(catalog):
    entries = {}
    for e in catalog.entries:
        op = e.instruction.op
        for key in (
            ("id", e.id),
            ("family", e.family),
            ("kind", op.kind),
            ("dtypes", (op.lhs, op.rhs, op.accumulator)),
        ):
            entries.setdefault(key, []).append(e)
    return MappingProxyType({k: tuple(v) for k, v in entries.items()})


def load_catalog(path):
    """Read one strict manifest. An external catalog cannot add Python providers."""
    try:
        return Catalog.from_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError(f"invalid intrinsic catalog {path!s}: {err}") from err


@lru_cache(maxsize=1)
def builtin_catalog():
    """Reference contracts. The signed dot product has widening inside the DSP variant."""
    i8 = ABI("int8", "int8", "int32")
    dot = Instruction(Operation("dot", 1, 1, 4, "int8", "int8", "int32", "update"))
    return Catalog(
        (
            Kernel("i8_dot4", "portable_dotp", dot, i8, Implementation("fixed", "dot_i8_v1")),
            Kernel(
                "pie_i8_dot16",
                "pie",
                Instruction(Operation("dot", 1, 1, 16, "int8", "int8", "int32", "update")),
                i8,
                Implementation("kernel", "pie_dot_i8_v1"),
                Requirements(kinds=("c",), runtimes=("crt",), extensions=("pie",)),
            ),
            Kernel(
                "i8_multi4",
                "portable_multi_dotp",
                Instruction(Operation("multi_dot", 1, 4, 4, "int8", "int8", "int32", "update")),
                ABI("int8", "int8", "int32", "pointer", "void"),
                Implementation("pair", "multi_i8_v1"),
            ),
            Kernel(
                "f32_dot4",
                "portable_dotp",
                Instruction(Operation("dot", 1, 1, 4, "float32", "float32", "float32", "update")),
                ABI("float32", "float32", "float32"),
                Implementation("kernel", "dot_f32_v1"),
                Requirements(alignment=4),
            ),
            Kernel(
                "ime1_i8_4x4x8",
                "ime1",
                Instruction(
                    Operation("gemm", 4, 4, 8, "int8", "int8", "int32", "update"),
                    Layout(strides="strided"),
                ),
                ABI("int8", "int8", "int32", "pointer", "void", ("a", "b", "acc", "lda", "ldc")),
                Implementation("kernel", "ime1_gemm_i8_v1"),
                Requirements(kinds=("llvm",), runtimes=("cpp",), extensions=("rvv", "ime1")),
                options=Codegen(inline="never"),
            ),
            Kernel(
                "rvv_i8_multi4",
                "rvv",
                Instruction(Operation("multi_dot", 1, 4, 4, "int8", "int8", "int32", "update")),
                ABI("int8", "int8", "int32", "pointer", "void"),
                Implementation("kernel", "rvv_multi_i8_v1"),
                Requirements(kinds=("llvm",), runtimes=("cpp",), extensions=("rvv",)),
                options=Codegen(inline="never"),
            ),
            Kernel(
                "arm_dot2",
                "packed_dotp",
                Instruction(
                    Operation("dot", 1, 1, 2, "int8", "int8", "int32", "update"), lane_dtype="int16"
                ),
                i8,
                Implementation("kernel", "arm_smlad_v1"),
                Requirements(extensions=("packed_dotp",)),
            ),
        )
    )
