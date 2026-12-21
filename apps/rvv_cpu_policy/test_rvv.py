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
"""Check RVV addressing, scalable feature extraction and multi-tile lowering."""
import pytest
import numpy as np
import tvm
from tvm import te, tir, meta_schedule as ms
from tvm.tir.tensor_intrin.riscv_cpu import rvv_vec_dot_product_kernels
DTYPES = [
    ("uint8", "int8", "int32"),
    ("int8", "int8", "int32"),
    ("float16", "float16", "float16"),
    ("float32", "float32", "float32"),
]


@pytest.mark.parametrize("dtypes", DTYPES)
def test_rvv_tile_addresses(dtypes):
    if not tvm.runtime.enabled("llvm") or "riscv64" not in tvm.target.codegen.llvm_get_targets():
        pytest.skip("Requires LLVM with RISC-V support")
    desc, impl = rvv_vec_dot_product_kernels(16, 8, *dtypes, 4)
    for func in (desc, impl):
        weights = func.buffer_map[func.params[1]]
        assert isinstance(weights.strides[0], tir.Var)
    pointers = []
    loops = []

    def collect(node):
        if isinstance(node, tir.Call) and node.op.same_as(tvm.ir.Op.get("tir.tvm_access_ptr")):
            pointers.append(node)
        if isinstance(node, tir.For):
            loops.append(node.loop_var)

    tir.stmt_functor.post_order_visit(impl.body, collect)
    a, b, c = [impl.buffer_map[x] for x in impl.params]
    (i,) = loops
    assert len(pointers) == 3
    for ptr, offset in zip(pointers, (a.elem_offset, b.elem_offset + i * b.strides[0], c.elem_offset + i)):
        tvm.ir.assert_structural_equal(ptr.args[2], offset)

    # Two K tiles within each parent row, with nonzero M and N tile positions.
    data = te.placeholder((4, 32), dtypes[0], name="A")
    weight = te.placeholder((24, 32), dtypes[1], name="B")
    k = te.reduce_axis((0, 32), name="k")
    out = te.compute(
        (4, 24),
        lambda i, j: te.sum(data[i, k].astype(dtypes[2]) * weight[j, k].astype(dtypes[2]), axis=k),
        name="dense",
    )
    sch = tir.Schedule(te.create_prim_func([data, weight, out]))
    block = sch.get_block("dense")
    _, j, k = sch.get_loops(block)
    _, ji = sch.split(j, factors=[None, 8])
    ko, ki = sch.split(k, factors=[None, 16])
    sch.reorder(ko, ji, ki)
    sch.decompose_reduction(block, ko)
    name = "test_rvv_tile_" + dtypes[0]
    tir.TensorIntrin.register(name, desc, impl, override=True)
    sch.tensorize(ji, name)
    lowered = tir.transform.LowerMatchBuffer()(tir.transform.ConvertBlocksToOpaque()(sch.mod))
    pointers.clear()
    tir.stmt_functor.post_order_visit(lowered["main"].body, collect)
    assert len(pointers) == 3
    # Evaluating all loop variables at one selects A[1,16], B[9,16], C[1,9].
    offsets = [tir.stmt_functor.substitute(p.args[2], {v: 1 for v in loops}) for p in pointers]
    assert [int(tvm.arith.Analyzer().simplify(x)) for x in offsets] == [48, 304, 33]

    target = tvm.target.Target(
        "llvm -mtriple=riscv64-linux-gnu -mcpu=generic-rv64 -mattr=+v,+zvl256b -num-cores=1"
    )
    ctx = ms.TuneContext(target=target, num_threads=1)
    candidate = ms.MeasureCandidate(sch, [])
    (features,) = ms.feature_extractor.PerStoreFeature().extract_from(ctx, [candidate])
    assert features.shape[0] and np.isfinite(features.numpy()).all()
