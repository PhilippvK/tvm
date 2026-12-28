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

"""Derive the exact three Q31 operations from the fused TE body.

A model names a trusted generator. It receives (entry, arithmetic) and returns
the body of a contiguous C function, or None if it cannot implement that case.
No profile or database record is interpreted as executable source.
"""
from dataclasses import asdict

from tvm import ir, tir
from tvm.script.ir_builder import IRBuilder, tir as T

from ...intrin.tensorize import _REGISTRY_LOCK
from ..model import _digest
from .residual import ResidualArithmetic


def _formula(p, a, b):
    def scale(i, x):
        return tir.call_intrin(
            "int32", "tir.q_multiply_shift", x, p.multipliers[i], 31, p.shifts[i]
        )

    def branch(i, x):
        return scale(i, (x.astype("int32") - p.zero_points[i]) * (1 << p.left_shift))

    total = branch(0, a) + branch(1, b)
    y = p.zero_points[-1] + scale(2, total)
    y = tir.max(tir.min(y, 127), -128).astype("int8")
    if p.clip != (-128, 127):
        y = tir.max(tir.min(y, tir.const(p.clip[1], "int8")), tir.const(p.clip[0], "int8"))
    return y


def parameters(fn, block, spec):
    """Match the whole expression before giving a generator the integer parameters."""
    args = [fn.buffer_map[v] for v in fn.params]
    if len(args) != 3 or any(
        b.dtype != "int8" or tuple(map(int, b.shape)) != spec.shape or b.strides for b in args
    ):
        return None
    store = block.body
    if not isinstance(store, tir.BufferStore) or not store.buffer.same_as(args[2]):
        return None
    calls = []

    def visit(expr):
        if isinstance(expr, tir.Call) and expr.op.same_as(ir.Op.get("tir.q_multiply_shift")):
            calls.append(expr)

    tir.stmt_functor.post_order_visit(store.value, visit)
    if len(calls) != 3 or any(
        len(c.args) != 4
        or not all(isinstance(x, tir.IntImm) for x in c.args[1:])
        or int(c.args[2]) != 31
        or not 0 < int(c.args[1]) < 2 ** 31
        or not -31 <= int(c.args[3]) <= 0
        for c in calls
    ):
        return None
    p = ResidualArithmetic(
        tuple(int(c.args[1]) for c in calls),
        tuple(int(c.args[3]) for c in calls),
        spec.zero_points,
        spec.left_shift,
        spec.clip,
    )
    expected = _formula(p, *(tir.BufferLoad(buf, store.indices) for buf in args[:2]))
    return p if ir.structural_equal(expected, store.value) else None


def _description(lanes, params):
    n = tir.const(lanes, "int64")
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("desc")
            a = T.arg("a", T.Buffer((n,), "int8", offset_factor=1))
            b = T.arg("b", T.Buffer((n,), "int8", offset_factor=1))
            c = T.arg("c", T.Buffer((n,), "int8", offset_factor=1))
            with T.block("root"):
                T.reads(a[0:n], b[0:n])
                T.writes(c[0:n])
                with T.serial(n) as i:
                    with T.block("add"):
                        v = T.axis.spatial(n, i)
                        T.reads(a[v], b[v])
                        T.writes(c[v])
                        T.buffer_store(c, _formula(params, a[v], b[v]), [v])
    return builder.get()


def register(entry, params, body):
    """Register this exact implementation once, including its import in the TIR."""
    if type(body) is not str or not body.strip() or "\0" in body:
        raise ValueError("invalid residual provider body")
    key = _digest("crt.add.import", (entry, asdict(params), body))
    name = "flex_add_" + key
    # CSourceModule emits a non-const forward declaration for access_ptr.
    # Use that ABI and expose only const input views to the generated body.
    src = (
        f"#ifndef {name}_DEFINED\n#define {name}_DEFINED\n"
        f"static inline void {name}(int8_t* a, int8_t* b, int8_t* out) {{\n"
        "  const int8_t *lhs = a, *rhs = b;\n"
        f"{body}\n}}\n#endif\n"
    )
    desc = _description(entry.lanes, params)
    root = desc.body.block
    a, b, c = [desc.buffer_map[v] for v in desc.params]
    call = tir.call_extern("void", name, a.access_ptr("r"), b.access_ptr("r"), c.access_ptr("w"))
    action = tir.AttrStmt(
        tir.const(0, "int32"), "pragma_import_c", tir.StringImm(src), tir.Evaluate(call)
    )
    impl = desc.with_body(
        tir.BlockRealize([], True, tir.Block([], root.reads, root.writes, "root", action))
    )
    with _REGISTRY_LOCK:
        existing = tir.TensorIntrin.get(name, allow_missing=True)
        if existing is None:
            tir.TensorIntrin.register(name, desc, impl)
        elif not (
            ir.structural_equal(existing.desc, desc) and ir.structural_equal(existing.impl, impl)
        ):
            raise ValueError(f"conflicting TensorIntrin definition for {name}")
    return name
