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

"""TIR lowering for a complete native dense contraction, one output owner per tile."""

from math import gcd

from tvm import tir
from ...intrin.native import panel_for


def lower_panel(original, entry, cpu_ids, *, plan=None):
    """Lower a checked packed dense. Parallelize independent row groups first."""
    p = panel_for(entry)
    group = entry.options.row_group if plan is None else plan.rows
    workers = len(cpu_ids)
    sch = tir.Schedule(original, seed=1, debug_mask="all")
    block = sch.get(sch.get_block("flex_packed_dense"))
    if (
        str(block.annotations.get("flex.kernel_id")) != entry.id
        or str(block.annotations.get("flex.kernel_digest")) != entry.digest
    ):
        raise ValueError("unverified native dense block")
    func = original["main"]
    x, b, y = (func.buffer_map[arg] for arg in func.params)
    m, k = map(int, x.shape)
    n = int(y.shape[1])
    if (
        not p.fits(m, n, k)
        or m % (p.m * group)
        or tuple(map(int, y.shape)) != (m, n)
        or tuple(map(int, b.shape)) != (n // p.n, k // p.step, p.n, p.step)
        or (x.dtype, b.dtype, y.dtype) != ("int8", "int8", "int32")
        or any(buf.strides for buf in (x, b, y))
    ):
        raise ValueError("unexpected full-reduction buffers")

    # When M is very small, split N among workers sharing one row group.
    # Otherwise each panel of A needs packing only once. The general
    # contiguous partition also supports non-power-of-two shapes.
    rows = m // (p.m * group)
    splits = gcd(n // p.n, max(1, workers // rows))
    if plan is not None:
        splits = plan.splits
    columns = n // splits
    chunks = rows * splits
    span = p.m * k
    length = tir.const(k, "int64")
    ldc = tir.const(n, "int64")
    ib = tir.ir_builder.create()
    with ib.for_range(0, workers, name="worker", kind="parallel") as tid:
        if p.pack_symbol:
            scratch = ib.allocate("int8", group * span, name="panel_a", scope="local").asobject()
        start = tid * chunks // workers
        extent = (tid + 1) * chunks // workers - start
        with ib.for_range(0, extent, name="chunk") as index:
            chunk = tid + index * workers if plan is not None and plan.cyclic else start + index
            base = chunk // splits * group
            column = chunk % splits * columns
            if p.pack_symbol:
                with ib.for_range(0, group, name="pack") as row:
                    ib.emit(
                        tir.call_extern(
                            "void",
                            p.pack_symbol,
                            x.access_ptr("r", offset=(base + row) * span),
                            scratch.access_ptr("w", offset=row * span),
                            length,
                        )
                    )

            def compute(row, tile):
                j = column + tile * p.n
                left = (
                    scratch.access_ptr("r", offset=row * span)
                    if p.pack_symbol
                    else x.access_ptr("r", offset=(base + row) * span)
                )
                ib.emit(
                    tir.call_extern(
                        "void",
                        p.symbol,
                        left,
                        b.access_ptr("r", offset=j * k),
                        y.access_ptr("w", offset=(base + row) * p.m * n + j),
                        length,
                        ldc,
                    )
                )

            if plan is None:
                with ib.for_range(0, columns // p.n, name="panel_n") as tile:
                    with ib.for_range(0, group, name="panel_m") as row:
                        compute(row, tile)
            else:
                width = plan.columns
                kind = "unroll" if plan.unroll else "serial"
                with ib.for_range(0, columns // p.n // width, name="block_n") as cb:
                    if plan.rows_first:
                        with ib.for_range(0, group, name="panel_m") as row:
                            with ib.for_range(0, width, name="panel_n", kind=kind) as tile:
                                compute(row, cb * width + tile)
                    else:
                        with ib.for_range(0, width, name="panel_n", kind=kind) as tile:
                            with ib.for_range(0, group, name="panel_m") as row:
                                compute(row, cb * width + tile)
    return func.with_body(ib.get()).with_cpu_affinity(cpu_ids)
