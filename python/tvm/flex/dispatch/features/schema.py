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

"""Versioned numeric site fields. All identity and outcome fields stay outside the matrix."""

from dataclasses import dataclass
from typing import Tuple

from tvm import tir
from ..model import _Document, VERSION

MODES = ("stock", "constant", "abi", "geometry", "kernel")
_OPERANDS = ("a", "b", "acc")
_FIELDS = """tile_m tile_n tile_k lanes macs update pointer noalias
dot multi_dot gemv gemm widened lane_bits
llvm crt specific fixed generated_pair generated_kernel
always_inline never_inline explicit_unroll unroll_hint vector_hint interleave_hint
lhs_k_first rhs_k_first lanes_n_first interleave strided padded masked
packed_rhs required_alignment scratch_bytes
static_sites conditional depth unrolled_loops vector_loops parallel_loops
requested_workers restricted_group scalable_vector""".split()
_OPTIONAL = """invocations reduction_chunks tail_m tail_n tail_k
reuse_a reuse_b reuse_acc core_count group_size vector_min_bits vector_max_bits
unrolled_extent logical_read_bytes logical_write_bytes""".split()
for _operand in _OPERANDS:
    _FIELDS.extend(
        _operand + "_" + s
        for s in (
            "bits",
            "signed",
            "float",
            "position",
            "dimensions",
            "alignment",
            "global",
            "read_bytes",
            "write_bytes",
        )
    )
    _OPTIONAL.extend(_operand + "_" + s for s in ("stride_bytes", "row_stride_bytes"))
for _i in range(4):
    _OPTIONAL.extend((f"inner_{_i}_extent", f"inner_{_i}_unrolled"))


def _columns(mode, base_width):
    names = [f"store_{i}" for i in range(base_width)]
    if mode != "stock":
        names.extend(("kernel_row", "init_row"))
        names.extend(_FIELDS)
        for key in _OPTIONAL:
            names.extend((key, key + "_known"))
    return tuple(names)


@dataclass(frozen=True)
class Schema(_Document):
    """The actual native extractor width and ordered fields are part of model compatibility."""

    mode: str
    base_width: int
    columns: Tuple[str, ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        if self.mode not in MODES or self.base_width <= 0 or self.base_width > len(self.columns):
            raise ValueError("invalid extractor mode or native base width")
        if self.columns != _columns(self.mode, self.base_width):
            raise ValueError("feature columns do not match schema")

    @property
    def width(self):
        return len(self.columns)


def schema_for(mode, base_width):
    return Schema(mode, base_width, _columns(mode, base_width))


def _bits(dtype):
    return int(dtype.removeprefix("u").removeprefix("int").removeprefix("float"))


def _geometry(site):
    a, b, acc = (v.shape for v in site.views)
    op = site.entry.instruction.op
    if len(a) == 2 and len(b) == 4 and len(acc) == 2:
        return acc[0], acc[1], a[1]
    if len(a) == 1 and len(b) == 2 and len(acc) == 1:
        return op.m, acc[0], a[0]
    return None, None, None


def _tile_extent(dim, tile):
    return (dim + tile - 1) // tile if dim is not None else None


def _scale(value, factor):
    return value * factor if value is not None else None


def _fields(site, state, count):
    kernel = site.entry
    abi, insn, req, options = kernel.abi, kernel.instruction, kernel.requirements, kernel.options
    op, layout = insn.op, insn.layout
    core = state.profile.core
    family = next(f for f in state.profile.families if f.name == kernel.family)
    group = next((g for g in core.groups if g.name == family.group), None)
    vector = core.isa.vector
    m, n, k = _geometry(site)
    chunks = _tile_extent(k, op.k)
    unrolled = [extent for kind, extent in site.loops if kind == tir.ForKind.UNROLLED]
    unrolled_extent = 1
    for extent in unrolled:
        if extent is None:
            unrolled_extent = None
            break
        unrolled_extent *= extent
    fields = dict(
        tile_m=op.m,
        tile_n=op.n,
        tile_k=op.k,
        lanes=op.m * op.n,
        macs=op.m * op.n * op.k,
        update=op.reduction == "update",
        pointer=abi.passing == "pointer",
        noalias=abi.noalias,
        widened=insn.lane_dtype is not None,
        lane_bits=_bits(insn.lane_dtype or op.lhs),
        llvm=state.kind == "llvm",
        crt=state.runtime.mode == "crt",
        specific=bool(req.extensions),
        fixed=kernel.implementation.mode == "fixed",
        generated_pair=kernel.implementation.mode == "pair",
        generated_kernel=kernel.implementation.mode == "kernel",
        always_inline=options.inline == "always",
        never_inline=options.inline == "never",
        explicit_unroll=options.explicit_unroll,
        unroll_hint=options.unroll,
        vector_hint=options.vectorize,
        interleave_hint=options.interleave,
        lhs_k_first=layout.lhs_order == "km",
        rhs_k_first=layout.rhs_order == "kn",
        lanes_n_first=layout.lane_order == "nm",
        interleave=layout.interleave,
        strided=layout.strides == "strided",
        padded=layout.tails == "padded",
        masked=layout.tails == "masked",
        packed_rhs=len(site.views[1].shape) == 4,
        required_alignment=req.alignment,
        scratch_bytes=req.workspace,
        static_sites=count,
        conditional=site.conditional,
        depth=len(site.loops),
        unrolled_loops=len(unrolled),
        vector_loops=sum(kind == tir.ForKind.VECTORIZED for kind, _ in site.loops),
        parallel_loops=sum(kind == tir.ForKind.PARALLEL for kind, _ in site.loops),
        requested_workers=state.threads,
        restricted_group=family.group != "all",
        scalable_vector=vector is not None and vector.kind == "scalable",
        invocations=site.invocations,
        reduction_chunks=chunks,
        reuse_a=_tile_extent(n, op.n),
        reuse_b=_tile_extent(m, op.m),
        reuse_acc=chunks,
        core_count=core.count,
        group_size=group.count if group else core.count,
        vector_min_bits=vector.min_bits if vector else None,
        vector_max_bits=vector.max_bits if vector else None,
        unrolled_extent=unrolled_extent,
    )
    for kind in ("dot", "multi_dot", "gemv", "gemm"):
        fields[kind] = op.kind == kind
    for axis, dim, tile in zip("mnk", (m, n, k), (op.m, op.n, op.k)):
        fields["tail_" + axis] = dim % tile if dim is not None else None
    reads = writes = 0
    for name, view, dtype, length in zip(
        _OPERANDS,
        site.views,
        (abi.lhs, abi.rhs, abi.accumulator),
        (op.m * op.k, op.n * op.k, op.m * op.n),
    ):
        bits = _bits(dtype)
        size = bits // 8
        read = length * size
        write = read if name == "acc" and site.writes_acc else 0
        reads += read
        writes += write
        fields.update(
            {
                name + "_" + key: value
                for key, value in {
                    "bits": bits,
                    "signed": dtype.startswith("int"),
                    "float": dtype.startswith("float"),
                    "position": abi.order.index(name),
                    "dimensions": len(view.shape),
                    "alignment": view.alignment,
                    "global": view.scope == "global",
                    "read_bytes": read,
                    "write_bytes": write,
                    "stride_bytes": _scale(view.stride, size),
                    "row_stride_bytes": _scale(view.row_stride, size),
                }.items()
            }
        )
    fields["logical_read_bytes"] = _scale(site.invocations, reads)
    fields["logical_write_bytes"] = _scale(site.invocations, writes)
    inner = site.loops[::-1]
    for i in range(4):
        fields[f"inner_{i}_extent"] = inner[i][1] if i < len(inner) else None
        fields[f"inner_{i}_unrolled"] = (
            inner[i][0] == tir.ForKind.UNROLLED if i < len(inner) else None
        )
    return fields


_ABI = set(_FIELDS[: _FIELDS.index("static_sites")]) | {
    operand + "_" + field
    for operand in _OPERANDS
    for field in ("bits", "signed", "float", "position")
}


def _encode(mode, fields, init):
    result = [int(not init), int(init)]
    for name in _FIELDS:
        include = (
            mode == "kernel"
            or (mode == "abi" and name in _ABI)
            or (mode == "geometry" and name not in _ABI)
        )
        result.append(fields.get(name, 0) if include else 0)
    for name in _OPTIONAL:
        value = fields.get(name) if mode in ("geometry", "kernel") else None
        result.extend((value if value is not None else 0, value is not None))
    return result


def values(mode, site, state, count):
    return _encode(mode, _fields(site, state, count), False)


def initialization(mode, item):
    size = _bits(item.dtype) // 8
    return _encode(
        mode,
        dict(
            acc_write_bytes=size,
            invocations=item.invocations,
            logical_write_bytes=_scale(item.invocations, size),
        ),
        True,
    )
