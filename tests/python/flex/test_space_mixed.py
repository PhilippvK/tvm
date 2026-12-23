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

"""One native postprocessor for multiple scalar, distinct and repeated kernel blocks."""

import numpy as np
import pytest
import tvm
from tvm import te, tir
from tvm.flex.dispatch import space
from tvm.flex.intrin.artifact import artifact
from tvm.flex.target import resolve
from tvm.topi.flex_cpu.scalar import dense
from tvm.topi.flex_cpu.tensorize import packed_dense

from compiler_fixtures import CPU

PROVIDERS = ("i8_multi4", "i8_dot4", None, "i8_multi4")


def mixed(state):
    x = te.placeholder((3, 8), "int8", name="data")
    args = [x]
    outs = []
    for i, key in enumerate(PROVIDERS):
        if key:
            op = state.profile.catalog.get(key).instruction.op
            shape = (4 // op.n, 8 // op.k, op.n, op.k)
        else:
            shape = (4, 8)
        w = te.placeholder(shape, "int8", name=f"weight_{i}")
        args.append(w)
        outs.append(packed_dense(x, w, state, key) if key else dense(x, w, "int32"))
    return te.create_prim_func(args + outs)


def _check_outputs(module, state):
    x = np.arange(24, dtype="int8").reshape(3, 8) - 9
    args = [tvm.nd.array(x)]
    expected = []
    for i, key in enumerate(PROVIDERS):
        w = np.arange(32, dtype="int8").reshape(4, 8) - 22 + i
        expected.append(x.astype("int32") @ w.T)
        if key:
            op = state.profile.catalog.get(key).instruction.op
            w = w.reshape(4 // op.n, op.n, 8 // op.k, op.k).transpose(0, 2, 1, 3).copy()
        args.append(tvm.nd.array(w))
    outputs = [tvm.nd.empty((3, 4), dtype="int32") for _ in expected]
    module["main"](*args, *outputs)
    for result, ref in zip(outputs, expected):
        np.testing.assert_array_equal(result.numpy(), ref)


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_mixed_one_import_per_kernel_and_exact_replay(kind, tmp_path):
    target = tvm.target.Target(CPU.replace("llvm", kind))
    state = resolve(target)
    ctx = space.prim_func_context(
        mixed(state), target, space.Config(row_tiles=(3,), unroll=(3,)), seed=71
    )
    (post,) = ctx.space_generator.postprocs
    prefixes = ctx.generate_design_space()
    assert len(prefixes) == 6
    for index, sch in enumerate(prefixes):
        sch.enter_postproc()
        assert post.apply(sch)
        trace = sch.trace
        labels = [inst.kind.name for inst in trace.insts]
        assert labels.count("Tensorize") == 3
        assert labels.count("DecomposeReduction") == 3
        imports = [
            inst
            for inst in trace.insts
            if inst.kind.name == "Annotate" and str(inst.attrs[0]) == "pragma_import_" + kind
        ]
        assert len(imports) == 2
        restored = tir.Schedule(ctx.mod, debug_mask="all", seed=43)
        trace.apply_to_schedule(restored, remove_postproc=False)
        tvm.ir.assert_structural_equal(sch.mod, restored.mod)
        if "Unroll" not in labels:
            continue
        mod = tvm.build(restored.mod, target=target)
        if kind == "c":
            for key in ("i8_multi4", "i8_dot4"):
                assert mod.get_source().count(artifact(state, key).payload) == 1
            path = str(tmp_path / f"mixed{index}.so")
            mod.export_library(path, cc="gcc")
            mod = tvm.runtime.load_module(path)
        _check_outputs(mod, state)


def test_late_invalid_owner_leaves_every_other_block_untouched():
    target = tvm.target.Target(CPU)
    func = mixed(resolve(target))
    ctx = space.prim_func_context(func, target, seed=5)
    sch = ctx.generate_design_space()[0]
    sch.unannotate(sch.get_block("flex_packed_dense_2"), "flex.options")
    sch.enter_postproc()
    original = sch.mod
    (post,) = ctx.space_generator.postprocs
    assert not post.apply(sch)
    tvm.ir.assert_structural_equal(sch.mod, original)
    assert all(inst.kind.name != "Tensorize" for inst in sch.trace.insts)
    damaged = tir.Schedule(func)
    damaged.unannotate(damaged.get_block("flex_packed_dense_1"), "flex.kernel_digest")
    with pytest.raises(ValueError, match="metadata"):
        space.prim_func_context(damaged.mod["main"], target, seed=5)


def test_mutator_changes_all_four_decisions_together():
    target = tvm.target.Target(CPU)
    ctx = space.prim_func_context(
        mixed(resolve(target)), target, space.Config(unroll=(), row_tiles=(1, 3)), seed=8
    )
    original = next(s.trace for s in ctx.generate_design_space() if s.trace.decisions)
    mutant = next(iter(ctx.space_generator.mutator_probs)).apply(original)
    assert len(mutant.decisions) == 4

    def rows(trace):
        return {int(pair[-1]) for pair in trace.decisions.values()}

    assert (rows(original), rows(mutant)) in [({1}, {3}), ({3}, {1})]
    sch = tir.Schedule(ctx.mod)
    mutant.apply_to_schedule(sch, remove_postproc=False)
    sch.enter_postproc()
    assert ctx.space_generator.postprocs[0].apply(sch)


def test_primitive_context_rejects_scheduled_and_unowned_inputs():
    target = tvm.target.Target(CPU)
    scheduled = tir.Schedule(mixed(resolve(target)))
    row = scheduled.get_loops(scheduled.get_block("flex_dense"))[0]
    scheduled.parallel(row)
    with pytest.raises(ValueError, match="scheduled"):
        space.prim_func_context(scheduled.mod["main"], target, seed=1)
    x = te.placeholder((8,), "int8", name="data")
    y = te.compute((8,), lambda i: x[i] + 1, name="unowned")
    with pytest.raises(ValueError, match="owner"):
        space.prim_func_context(te.create_prim_func([x, y]), target, seed=1)
    with pytest.raises(ValueError, match="PrimFunc"):
        space.prim_func_context(scheduled.mod, target, seed=1)
