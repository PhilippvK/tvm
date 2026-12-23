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

"""Check native per-store coverage and ownership of opaque update calls."""

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, tir
from tvm.flex.dispatch import features, space
from tvm.flex.intrin.tensorize import register, tensorized_tile
from tvm.flex.target import resolve
from tvm.meta_schedule.search_strategy import MeasureCandidate

from compiler_fixtures import CPU, extract, get_task, one_dense
from test_space_mixed import mixed


def measure(sch):
    args = ms.arg_info.ArgInfo.from_prim_func(sch.mod["main"])
    return MeasureCandidate(sch, args)


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize(
    "key,passing", [("i8_multi4", "pointer"), ("i8_dot4", "value"), ("f32_dot4", "value")]
)
def test_one_tile_gets_one_owner_even_with_no_native_store(kind, key, passing):
    target = tvm.target.Target(CPU.replace("llvm", kind))
    state = resolve(target)
    bound = register(state, key)
    tile = tensorized_tile(bound)
    sch = tir.Schedule(tvm.ir.load_json(tvm.ir.save_json(tile)))
    ctx = ms.TuneContext(mod=tile, target=target, num_threads=1)
    result = features.inspect(sch, target)
    (site,) = result.sites
    assert (site.kernel, site.passing, site.invocations) == (key, passing, 1)
    assert site.k == 4 and site.n == bound.kernel.instruction.op.n
    assert not result.planned
    ext = features.extractor("kernel")
    matrix = ext.extract_from(ctx, [measure(sch)])[0].numpy()
    assert matrix.shape == (1, ext.schema.width)
    assert np.isfinite(matrix).all()
    assert matrix[0, ext.schema.columns.index("kernel_row")] == 1
    assert ext.schema == features.Schema.from_json(ext.schema.to_json())
    assert not any(
        token in name
        for name in ext.schema.columns
        for token in ("latency", "hash", "rank", "cost", "success", "trial")
    )


def test_scalar_features_preserve_the_base_rows():
    spaces = space.create(extract(one_dense()), seed=2)
    ctx = spaces.for_task(get_task(spaces.extraction, "call0.scalar").id).context
    candidate = measure(ctx.generate_design_space()[0])
    base = ms.feature_extractor.PerStoreFeature().extract_from(ctx, [candidate])[0].numpy()
    ext = features.extractor("kernel")
    augmented = ext.extract_from(ctx, [candidate])[0].numpy()
    assert augmented.shape == (base.shape[0], ext.schema.width)
    np.testing.assert_array_equal(augmented[:, : base.shape[1]], base)
    np.testing.assert_array_equal(augmented[:, base.shape[1] :], 0)


def test_mixed_and_repeated_sites_match_after_losing_trace():
    target = tvm.target.Target(CPU)
    ctx = space.prim_func_context(
        mixed(resolve(target)), target, space.Config(orders=("mn",), rules=("serial",)), seed=71
    )
    (sch,) = ctx.generate_design_space()
    before = features.inspect(sch, target)
    assert not before.sites and len(before.planned) == 3
    sch.enter_postproc()
    assert ctx.space_generator.postprocs[0].apply(sch)
    after = features.inspect(sch, target)
    assert [s.kernel for s in after.sites] == ["i8_multi4", "i8_dot4", "i8_multi4"]
    assert [s.invocations for s in after.sites] == [6, 24, 6]
    fresh = tir.Schedule(tvm.ir.load_json(tvm.ir.save_json(sch.mod)))
    assert after.sites == features.inspect(fresh, target).sites
    ext = features.extractor("kernel")
    actual, restored = ext.extract_from(ctx, [measure(sch), measure(fresh)])
    np.testing.assert_array_equal(actual.numpy(), restored.numpy())
    assert actual.numpy()[:, ext.schema.columns.index("kernel_row")].sum() == 3


def tile_case():
    target = tvm.target.Target(CPU.replace("llvm", "c"))
    bound = register(resolve(target), "i8_multi4")
    return target, bound, tensorized_tile(bound)["main"]


def test_unknown_symbols_changed_payloads_and_missing_call_fail_closed():
    target, bound, func = tile_case()
    original = func.script()
    for before, after in [
        (bound.artifact.payload, bound.artifact.payload + " /* stale */"),
        (bound.artifact.symbol, "flex_uk_unknown"),
    ]:

        def change(node):
            if isinstance(node, tir.AttrStmt) and str(node.value.value) == before:
                return tir.AttrStmt(node.node, node.attr_key, tir.StringImm(after), node.body)
            if (
                isinstance(node, tir.Call)
                and node.op.name == "tir.call_extern"
                and node.args[0].value == before
            ):
                return tir.call_extern(node.dtype, after, *node.args[1:])

        changed = tir.stmt_functor.ir_transform(func.body, None, change)
        with pytest.raises(ValueError, match="payload|symbol"):
            features.inspect(tir.Schedule(func.with_body(changed)), target)

    def drop(node):
        if isinstance(node, tir.Evaluate):
            return tir.Evaluate(0)

    missing = tir.stmt_functor.ir_transform(func.body, None, drop)
    with pytest.raises(ValueError, match="payload|missing"):
        features.inspect(tir.Schedule(func.with_body(missing)), target)
    assert original == func.script()


def test_unknown_invocations_are_masked_and_no_symbol_is_registered(monkeypatch):
    target, _, func = tile_case()

    def forbid(*args, **kwargs):
        pytest.fail("feature extraction must not register intrinsics")

    monkeypatch.setattr(tir.TensorIntrin, "register", forbid)
    var = tir.Var("n", "int32")
    index = tir.Var("i", "int32")
    for wrap in (
        lambda body: tir.IfThenElse(var > 1, body, None),
        lambda body: tir.For(index, 0, var, tir.ForKind.SERIAL, body),
    ):
        new = tir.PrimFunc([*func.params, var], wrap(func.body), buffer_map=func.buffer_map)
        sch = tir.Schedule(new, debug_mask=0)
        (site,) = features.inspect(sch, target).sites
        assert site.invocations is None
        ext = features.extractor()
        ctx = ms.TuneContext(mod=sch.mod, target=target, num_threads=1)
        # ArgInfo cannot encode a scalar extent in this TVM release. No runner consumes it.
        result = ext.extract_from(ctx, [MeasureCandidate(sch, [])])[0].numpy()
        assert result[0, ext.schema.columns.index("invocations_known")] == 0
        assert np.isfinite(result).all()


def test_unrelated_externs_remain_separate():
    target, _, _ = tile_case()
    sch = tir.Schedule(tir.PrimFunc([], tir.Evaluate(tir.call_extern("int32", "other_library"))))
    analysis = features.inspect(sch, target)
    assert not analysis.sites and analysis.unrelated_calls == 1


def option_cases(tmp_path):
    from space_fixtures import option_target

    target = option_target(tmp_path / "local", "c")
    state = resolve(target)
    tiles = [tensorized_tile(register(state, k)) for k in ("i8_multi4", "unrolled")]
    ctx = ms.TuneContext(mod=tiles[0], target=target, num_threads=1)
    return ctx, [measure(tir.Schedule(t)) for t in tiles]


def test_constant_row_and_descriptor_audit_distinguish_duplicates(tmp_path):
    ctx, candidates = option_cases(tmp_path)
    first, second = candidates
    batch = [first, second, first]
    report = features.audit(ctx, batch, modes=("stock", "constant", "kernel"))
    assert report == features.Audit.from_json(report.to_json())
    assert report.duplicates == ((0, 2),)
    stock, constant, kernel = report.modes
    assert stock.absent == (0, 1, 2) and stock.rows == (0, 0, 0)
    assert constant.rows == kernel.rows == (1, 1, 1)
    assert constant.schema.columns == kernel.schema.columns
    assert constant.collisions == ((0, 1, 2),) and not kernel.collisions
    assert report.sites == (1, 1, 1) and not kernel.absent
    ext = features.extractor()
    col = ext.schema.columns.index
    a, b, c = [x.numpy() for x in ext.extract_from(ctx, batch)]
    np.testing.assert_array_equal(a, c)
    assert a[0, col("explicit_unroll")] == 0 and b[0, col("explicit_unroll")] == 1
    assert (a[0, col("logical_read_bytes")], a[0, col("logical_write_bytes")]) == (36, 16)
    assert a[0, col("a_signed")] and a[0, col("a_bits")] == 8
    for received, expected in zip(ext.extract_from(ctx, candidates[::-1]), (b, a)):
        np.testing.assert_array_equal(received.numpy(), expected)


def test_abi_geometry_ablations_and_m4_widening_do_not_need_hardware():
    target = tvm.target.Target("c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp")
    tile = tensorized_tile(register(resolve(target), "arm_dot2"))
    ctx = ms.TuneContext(mod=tile, target=target, num_threads=1)
    candidate = measure(tir.Schedule(tile))
    result = {}
    for mode in ("constant", "abi", "geometry", "kernel"):
        ext = features.extractor(mode)
        result[mode] = ext.extract_from(ctx, [candidate])[0].numpy()[0]
    col = ext.schema.columns.index
    assert result["abi"][col("lane_bits")] == 16 and result["abi"][col("a_bits")] == 8
    assert result["abi"][col("specific")] and result["abi"][col("widened")]
    assert not result["abi"][col("invocations_known")]
    assert result["geometry"][col("invocations_known")] and not result["geometry"][col("a_bits")]
    np.testing.assert_array_equal(
        result["abi"] + result["geometry"] - result["constant"], result["kernel"]
    )


def test_shared_program_geometry_and_ordinary_epilogue_stores():
    target = tvm.target.Target(CPU)
    ctx = space.prim_func_context(
        mixed(resolve(target)), target, space.Config(orders=("mn",), rules=("serial",)), seed=9
    )
    (sch,) = ctx.generate_design_space()
    sch.enter_postproc()
    assert ctx.space_generator.postprocs[0].apply(sch)
    pristine = sch.mod.script()
    ext = features.extractor()
    matrix = ext.extract_from(ctx, [measure(sch)])[0].numpy()
    col = ext.schema.columns.index
    assert len(matrix) >= 7  # three initializations, scalar work and three sites
    assert not np.any(matrix[:-6, ext.schema.base_width :])
    assert (matrix[-6:-3, col("init_row")] == 1).all()
    assert (matrix[-6:-3, col("logical_write_bytes")] == 48).all()
    assert not np.any(matrix[-3:, : ext.schema.base_width])
    rows = matrix[-3:]
    assert list(rows[:, col("invocations")]) == [6, 24, 6]
    assert list(rows[:, col("reuse_a")]) == [1, 4, 1]
    assert (rows[:, col("reduction_chunks")] == 2).all() and (rows[:, col("reuse_b")] == 3).all()
    assert (rows[:, col("tail_k_known")] == 1).all() and not rows[:, col("tail_k")].any()
    assert pristine == sch.mod.script()


def test_nested_value_epilogue_and_contradictory_trace():
    from types import SimpleNamespace

    target = tvm.target.Target(CPU.replace("llvm", "c"))
    bound = register(resolve(target), "i8_dot4")
    func = tensorized_tile(bound)["main"]

    def epilogue(node):
        if isinstance(node, tir.BufferStore):
            return tir.BufferStore(node.buffer, node.value + 3, node.indices)

    changed = tir.stmt_functor.ir_transform(func.body, None, epilogue)
    sch = tir.Schedule(func.with_body(changed))
    ctx = ms.TuneContext(mod=sch.mod, target=target, num_threads=1)
    ext = features.extractor()
    out = ext.extract_from(ctx, [measure(sch)])[0].numpy()
    assert out.shape[0] == 2
    assert out[1, ext.schema.columns.index("acc_write_bytes")] == 0
    assert out[:, ext.schema.columns.index("kernel_row")].tolist() == [0, 1]
    inst = SimpleNamespace(kind=SimpleNamespace(name="Tensorize"), attrs=["flex_stale"])
    stale = SimpleNamespace(mod=sch.mod, trace=SimpleNamespace(insts=[inst]))
    with pytest.raises(ValueError, match="trace"):
        features.inspect(stale, target)
