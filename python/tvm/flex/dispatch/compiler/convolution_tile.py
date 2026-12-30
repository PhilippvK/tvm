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

"""Arithmetic of one complete group, before external calls or pointer binding.

The logical position view is row-major, including border values. Only the
chosen private panel and one output tile need storage at the deployment ABI.
"""

from dataclasses import replace

from tvm import ir, te, tir
from tvm.script.ir_builder import IRBuilder, tir as T

from ...intrin.tensorize import publish
from .requantize import high_word

PRODUCT = "flex_product"
PATCH = "flex_patch"
STORE = "flex_store"
SCATTER = "flex_transpose"


def _rescale(value, params):
    bias, multiplier, shift, zero = params
    scaled = high_word(value + bias, multiplier, shift, double=True) + zero
    return tir.Cast("int8", tir.max(tir.min(scaled, 127), -128))


def _panel(s):
    """Same NK-nk packed reduction as deployed dense. One private group at a time."""
    m, n, k = s.m, s.n, s.k
    op = s.entry.instruction.op
    a = te.placeholder((m, k), "int8", name="image_view")
    b = te.placeholder((n // op.n, k // op.k, op.n, op.k), "int8", name="weights")
    r = te.reduce_axis((0, k), "r")
    data = te.compute((m, k), lambda i, j: a[i, j], name=PATCH) if s.entry.native.pack_symbol else a
    c = te.compute(
        (m, n),
        lambda i, j: te.sum(
            data[i, r].astype("int32")
            * b[j // op.n, r // op.k, j % op.n, r % op.k].astype("int32"),
            axis=r,
        ),
        name=PRODUCT,
    )
    return te.create_prim_func([a, b, c])


def _broadcast(s):
    g = s.geometry
    w, k, n = g.width, s.k, s.columns
    r = te.reduce_axis((0, k), "r")
    shape = g.weight_shape[:-1] if g.lanes == "channels" else g.weight_shape
    b = te.placeholder(shape, "int8", name="weights")
    if g.lanes == "positions":
        a = te.placeholder((w, k), "int8", name="image_view")
        panel = te.compute((k, w), lambda i, j: a[j, i], name=PATCH)

        def pair(j, i):
            return panel[r, i], b[j, r]

    else:
        a = te.placeholder((k,), "int8", name="image_view")
        panel = te.compute((k,), lambda i: a[i], name=PATCH) if s.access == "local" else a

        def pair(j, i):
            return panel[r], b[j, r, i]

    def product(j, i):
        lhs, rhs = pair(j, i)
        return te.sum(lhs.astype("int32") * rhs.astype("int32"), axis=r)

    c = te.compute((n, w), product, name=PRODUCT)
    args = [a, b]
    if s.finish:
        params = te.placeholder((n, 4), "int32", name="parameters")
        args.append(params)
        store = te.compute(
            (n, w), lambda j, i: _rescale(c[j, i], [params[j, q] for q in range(4)]), name=STORE
        )
        if s.finish.scatter:
            source = store
            store = te.compute((w, n), lambda i, j: source[j, i], name=SCATTER)
    else:
        # The original checked Relay epilogue consumes this signed tile.
        store = te.compute((n, w), lambda j, i: c[j, i], name=STORE)
    return te.create_prim_func(args + [store])


def arithmetic(s, contract):
    func = _broadcast(s) if s.geometry else _panel(s)
    func = func.with_attr("flex.convolution", contract).with_attr("flex.position_groups", s.groups)
    return ir.IRModule({"main": func})


def _install(name, desc, call):
    root = desc.body.block
    impl = tir.Block([], root.reads, root.writes, "root", tir.Evaluate(call))
    publish(name, desc, desc.with_body(tir.BlockRealize([], True, impl)))
    return name


def transpose(s, *, scatter):
    """Transpose a patch slice or the completed column slab.

    Offsets for input rows refer to the unmaterialized image view. The
    deployment pass translates each one independently, including padding.
    """
    t = s.finish if scatter else s.pack
    rows, cols = (t.columns, t.rows) if scatter else (t.rows, t.columns)
    pitch_a, pitch_b = (cols, s.n) if scatter else (s.k, s.m)
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("transpose")
            a = T.arg("a", T.Buffer((rows, cols), "int8", strides=[pitch_a, 1], offset_factor=1))
            b = T.arg("b", T.Buffer((cols, rows), "int8", strides=[pitch_b, 1], offset_factor=1))
            with T.block("root"):
                T.reads(a[0:rows, 0:cols])
                T.writes(b[0:cols, 0:rows])
                with T.serial(cols) as i, T.serial(rows) as j:
                    with T.block("transpose"):
                        vi = T.axis.spatial(cols, i)
                        vj = T.axis.spatial(rows, j)
                        T.reads(a[vj, vi])
                        T.writes(b[vi, vj])
                        T.buffer_store(b, a[vj, vi], [vi, vj])
    desc = builder.get()
    a, b = [desc.buffer_map[v] for v in desc.params]
    if scatter:
        name = f"flex_scatter_{t.digest}_{s.n}"
        call = tir.call_extern("void", t.scatter, a.access_ptr("r"), b.access_ptr("w"), s.n)
    else:
        name = f"flex_pack_{t.digest}_{s.k}_{s.m}_{s.pad+128}"
        call = tir.call_extern(
            "void",
            t.function(s.pad),
            a.access_ptr("r", offset=-a.elem_offset),
            b.access_ptr("w"),
            *(a.elem_offset + i * pitch_a for i in range(rows)),
        )
    return _install(name, desc, call)


def rescale(s):
    """Require the exact signed Q31 expression, never a generic cast."""
    t = s.finish
    w = t.rows
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("rescale")
            a = T.arg("a", T.Buffer((w,), "int32", offset_factor=1))
            p = T.arg("p", T.Buffer((4,), "int32", offset_factor=1))
            b = T.arg("b", T.Buffer((w,), "int8", offset_factor=1))
            with T.block("root"):
                T.reads(a[0:w], p[0:4])
                T.writes(b[0:w])
                with T.serial(w) as i:
                    with T.block("store"):
                        vi = T.axis.spatial(w, i)
                        T.reads(a[vi], p[0:4])
                        T.writes(b[vi])
                        T.buffer_store(b, _rescale(a[vi], [p[j] for j in range(4)]), [vi])
    desc = builder.get()
    a, p, b = [desc.buffer_map[v] for v in desc.params]
    args = [] if t.scatter else [1]
    call = tir.call_extern(
        "void",
        t.symbol,
        a.access_ptr("rw" if t.scatter else "r"),
        b.access_ptr("w"),
        *args,
        *(p.vload([j]) for j in range(4)),
    )
    return _install("flex_rescale_" + t.digest, desc, call)


def register_stages(s):
    """Make this space self-contained before native database deserialization."""
    return replace(
        s,
        gather_name=transpose(s, scatter=False) if s.pack else "",
        rescale_name=rescale(s) if s.finish else "",
        scatter_name=transpose(s, scatter=True) if s.finish and s.finish.scatter else "",
    )
