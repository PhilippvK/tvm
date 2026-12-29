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

"""Specialize the full-reduction ABI to an exact K for TIR tensorization.

The logical copy and its sole consumer form one contract. A private packing
function may reorder this copy. Neither the cache nor its consumer is exposed
to any other computation. Only the complete spatial rule may install the pair.
"""
from tvm import tir
from tvm.script.ir_builder import IRBuilder, tir as T

from .native import panel_for
from .tensorize import publish


def panel_intrin(entry, k):
    op = entry.instruction.op
    m, n, q = op.m, op.n, op.k
    ldc = tir.Var("ldc", "int64")
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("desc")
            a = T.arg("a", T.Buffer((m, k), "int8", offset_factor=1))
            b = T.arg("b", T.Buffer((k // q, n, q), "int8", offset_factor=1))
            c = T.arg("c", T.Buffer((m, n), "int32", strides=[ldc, 1], offset_factor=1))
            with T.block("root"):
                T.reads(a[0:m, 0:k], b[0 : k // q, 0:n, 0:q])
                T.writes(c[0:m, 0:n])
                with T.serial(m) as i, T.serial(n) as j, T.serial(k) as r:
                    with T.block("update"):
                        vi = T.axis.spatial(m, i)
                        vj = T.axis.spatial(n, j)
                        vr = T.axis.reduce(k, r)
                        T.reads(c[vi, vj], a[vi, vr], b[vr // q, vj, vr % q])
                        T.writes(c[vi, vj])
                        T.buffer_store(
                            c,
                            c[vi, vj]
                            + a[vi, vr].astype("int32") * b[vr // q, vj, vr % q].astype("int32"),
                            [vi, vj],
                        )
    desc = builder.get()
    root = desc.body.block
    a, b, c = [desc.buffer_map[v] for v in desc.params]
    body = tir.Evaluate(
        tir.call_extern(
            "void",
            entry.native.symbol,
            a.access_ptr("r"),
            b.access_ptr("r"),
            c.access_ptr("w"),
            tir.const(k, "int64"),
            c.strides[0],
        )
    )
    impl = tir.Block([], root.reads, root.writes, "root", body)
    return desc, desc.with_body(tir.BlockRealize([], True, impl))


def pack_intrin(entry, k):
    m = entry.instruction.op.m
    with IRBuilder() as builder:
        with T.prim_func():
            T.func_name("pack")
            a = T.arg("a", T.Buffer((m, k), "int8", offset_factor=1))
            b = T.arg("b", T.Buffer((m, k), "int8", offset_factor=1))
            with T.block("root"):
                T.reads(a[0:m, 0:k])
                T.writes(b[0:m, 0:k])
                with T.serial(m) as i, T.serial(k) as j:
                    with T.block("copy"):
                        vi = T.axis.spatial(m, i)
                        vj = T.axis.spatial(k, j)
                        T.reads(a[vi, vj])
                        T.writes(b[vi, vj])
                        T.buffer_store(b, a[vi, vj], [vi, vj])
    desc = builder.get()
    root = desc.body.block
    a, b = [desc.buffer_map[v] for v in desc.params]
    body = tir.Evaluate(
        tir.call_extern(
            "void",
            entry.native.pack_symbol,
            a.access_ptr("r"),
            b.access_ptr("w"),
            tir.const(k, "int64"),
        )
    )
    impl = tir.Block([], root.reads, root.writes, "root", body)
    return desc, desc.with_body(tir.BlockRealize([], True, impl))


def register_panel(entry, k):
    """Bind the physical NK-nk matrix and optional private packing once per K."""
    panel = panel_for(entry)
    if not panel.fits(panel.m, panel.n, k):
        raise ValueError("the panel must cover K with complete unrolled steps")
    name = f"flex_panel_{entry.digest}_{k}"
    publish(name, *panel_intrin(entry, k))
    if panel.pack_symbol:
        publish(name + "_pack", *pack_intrin(entry, k))
    return name
