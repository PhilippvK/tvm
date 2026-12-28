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

"""Physical QACC tile, tensorization, and ESP32-P4 instruction contracts."""

import ctypes
from dataclasses import replace
import re
import subprocess

import numpy as np
import pytest
import tvm
from tvm import te, tir
from tvm.flex.intrin import pie
from tvm.flex.intrin.match import implementation_checks, target_checks
from tvm.flex.intrin.packing import pack_weight, unpack_weight
from tvm.flex.intrin.schema import Kernel, Layout
from tvm.flex.intrin.tensorize import register, tensorized_tile
from tvm.flex.target import resolve

from test_intrin_pie_loops import ARCH, GCC, DUMP, cross, target

AXES = ("channels", "positions")


def binding_for(tmp_path, k, axis, reduction="update"):
    entry = pie.qacc(k, axis, reduction=reduction)
    state = resolve(target(tmp_path, [entry]))
    return register(state, entry.id)


@pytest.mark.parametrize("axis", AXES)
def test_exact_contract(tmp_path, axis):
    entry = pie.qacc(27, axis)
    assert Kernel.from_json(entry.to_json()) == entry
    assert not list(implementation_checks(entry))
    assert not list(target_checks(entry, resolve(target(tmp_path, [entry], workers=2))))
    inst = entry.instruction
    op = inst.op
    assert (op.m, op.n, op.k) == ((1, 16, 27) if axis == "channels" else (16, 1, 27))
    assert op.kind == ("multi_dot" if axis == "channels" else "gemv")
    assert entry.abi.passing == "pointer" and entry.abi.returns == "void"
    assert inst.layout == (Layout(rhs_order="kn") if axis == "channels" else Layout(lhs_order="km"))
    for bad in (
        replace(entry, instruction=replace(inst, layout=Layout())),
        replace(entry, instruction=replace(inst, op=replace(op, k=1 << 17))),
        replace(entry, requirements=replace(entry.requirements, extensions=())),
        replace(entry, options=replace(entry.options, unroll=2)),
        replace(entry, abi=replace(entry.abi, order=("b", "a", "acc"))),
    ):
        assert list(implementation_checks(bad))
        with pytest.raises(ValueError):
            pie.profile([bad])
    with pytest.raises(ValueError):
        pie.qacc(16, "depthwise")
    with pytest.raises(ValueError):
        pie.qacc(16, axis, reduction="replace")
    fresh = pie.qacc(27, axis, reduction="initialize")
    rows = np.zeros((16, 54), dtype="int8")
    with pytest.raises(ValueError, match="one K tile"):
        pack_weight(rows, fresh)
    with pytest.raises(ValueError, match="one K tile"):
        unpack_weight(pack_weight(rows, entry), fresh)
    for k in (0, -1, True, 1 << 17):
        with pytest.raises(ValueError):
            pie.qacc(k, axis)


@pytest.mark.parametrize("axis", AXES)
def test_pack_across_tiles(axis):
    w = np.arange(32 * 54, dtype="int8").reshape(32, 54)
    entry = pie.qacc(27, axis)
    packed = pack_weight(w, entry, capacity=w.nbytes)
    assert packed.nbytes == w.nbytes and packed.flags.c_contiguous
    if axis == "channels":
        np.testing.assert_array_equal(
            packed.reshape(2, 54, 16), w.reshape(2, 16, 54).transpose(0, 2, 1)
        )
    else:
        np.testing.assert_array_equal(packed.reshape(32, 54), w)
    np.testing.assert_array_equal(unpack_weight(packed, entry), w)
    with pytest.raises(ValueError, match="storage"):
        pack_weight(w, entry, capacity=w.nbytes - 1)
    with pytest.raises(ValueError, match="complete"):
        pack_weight(w[:, :-1], entry)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("k", [1, 3, 16, 27, 144])
@pytest.mark.parametrize("reduction", ["update", "initialize"])
def test_tensorized_tile(tmp_path, k, axis, reduction):
    binding = binding_for(tmp_path, k, axis, reduction)
    module = tensorized_tile(binding)
    assert binding.artifact.symbol in module.script()
    # A full write-only tile needs neither a memory clear nor an accumulator reload.
    stores = []
    tir.stmt_functor.post_order_visit(
        module["main"].body,
        lambda node: stores.append(node) if isinstance(node, tir.BufferStore) else None,
    )
    assert not stores
    func = tir.TensorIntrin.get(binding.name)
    assert len(func.desc.body.block.reads) == (3 if reduction == "update" else 2)
    assert ("esp.ld.qacc" in binding.artifact.source) == (reduction == "update")

    def shape(i):
        return tuple(map(int, func.desc.buffer_map[func.desc.params[i]].shape))

    # The channel tile preserves the final unit axis of the Relay
    # [N/16,K,16,1] weight ABI in its buffer signature.
    assert shape(1) == ((k, 16, 1) if axis == "channels" else (k,))
    assert shape(2) == (16,)
    assert shape(0) == ((k,) if axis == "channels" else (k, 16))
    generated = tvm.build(module, target="c").get_source()
    assert "esp.vmulas.s8.qacc" in generated and "esp.zero.qacc" in generated
    assert "esp.lp." not in generated

    # Nonzero accumulators expose unwanted updates or overwrites. Also
    # exercise misalignment and a wrap near the INT32 boundary.
    so = tmp_path / "test.so"
    name = binding.artifact.symbol
    wrapper = f"\nvoid call(int8_t* a, int8_t* b, int32_t* c) {{ {name}(a,b,c); }}\n"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-shared",
            "-fPIC",
            "-Werror",
            "-DTVM_FLEX_PIE_PORTABLE_TEST=1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-x",
            "c",
            "-",
            "-o",
            str(so),
        ],
        input=binding.artifact.source + wrapper,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.call.argtypes = [ctypes.c_void_p] * 3
    lib.call.restype = None
    rng = np.random.default_rng(42)
    for off in (0, 1):
        a = rng.integers(-128, 128, int(np.prod(shape(0))) + off, dtype="int8")[off:].reshape(
            shape(0)
        )
        b = rng.integers(-128, 128, int(np.prod(shape(1))) + off, dtype="int8")[off:].reshape(
            shape(1)
        )
        c = np.arange(18, dtype="int32") + np.int32(2 ** 31 - 24)
        scalar, vector = (a, b) if axis == "channels" else (b, a)
        vector = vector.reshape(k, 16)
        scalar[0] = vector[0, 0] = -128
        expected = c.copy()
        if reduction == "initialize":
            expected[1:17] = 0
        expected[1:17] = (expected[1:17] + scalar.astype("int64") @ vector.astype("int64")).astype(
            "int32"
        )
        lib.call(a.ctypes.data, b.ctypes.data, c[1:].ctypes.data)
        np.testing.assert_array_equal(c, expected)


@cross
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("k", [1, 2, 3, 16, 27, 144, 576])
@pytest.mark.parametrize("reduction", ["update", "initialize"])
def test_rv32_qacc(tmp_path, k, axis, reduction):
    binding = binding_for(tmp_path, k, axis, reduction)
    obj = tmp_path / "test.o"
    wrapper = f"\nvoid run(int8_t* a,int8_t* b,int32_t* c){{{binding.artifact.symbol}(a,b,c);}}\n"
    subprocess.run(
        [
            GCC,
            "-march=" + ARCH + "_xespv2p1",
            "-mabi=ilp32f",
            "-O3",
            "-Werror",
            "-fstrict-aliasing",
            "-x",
            "c",
            "-c",
            "-",
            "-o",
            str(obj),
        ],
        input=binding.artifact.source + wrapper,
        text=True,
        check=True,
    )
    text = subprocess.check_output([DUMP, "-d", str(obj)], text=True)
    assert "esp.zero.qacc" in text
    assert len(re.findall(r"esp\.st\.qacc\.", text)) == 4
    assert len(re.findall(r"esp\.ld\.qacc\.", text)) == (4 if reduction == "update" else 0)
    assert "esp.vldbc.8.xp" in text and "esp.vmulas.s8.qacc" in text
    if k > 2:
        assert "esp.vmulas.s8.qacc.ld.ip" in text
    assert "esp.lp." not in text and "esp.zero.xacc" not in text


@cross
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("reduction", ["update", "initialize"])
def test_tensorized_tile_assembly(tmp_path, axis, reduction):
    """Include TIR's caller, where a lifted zero loop can turn into memset."""
    from tvm._ffi.libinfo import find_include_path

    binding = binding_for(tmp_path, 144, axis, reduction)
    source = tvm.build(tensorized_tile(binding), target="c").get_source()
    assembly = subprocess.run(
        [
            GCC,
            "-march=" + ARCH + "_xespv2p1",
            "-mabi=ilp32f",
            "-O2",
            *("-I" + p for p in find_include_path()),
            "-x",
            "c",
            "-S",
            "-",
            "-o",
            "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    assert "memset" not in assembly
    assert assembly.count("esp.zero.qacc") == 1
    assert assembly.count("esp.ld.qacc.") == (4 if reduction == "update" else 0)
    assert assembly.count("esp.st.qacc.") == 4


@pytest.mark.parametrize("axis", AXES)
def test_fresh_tile_requires_exact_init_and_call(tmp_path, axis):
    from tvm.flex.intrin.tensorize import _tile_description, remove_overwritten_init

    binding = binding_for(tmp_path, 27, axis, "initialize")
    schedule = tir.Schedule(_tile_description(binding.kernel))
    loop = schedule.get_loops(schedule.get_block("update"))[0]
    schedule.tensorize(loop, binding.name, preserve_unit_iters=False)
    original = schedule.mod
    fn = original["main"]
    before = tvm.ir.structural_hash(fn)
    lowered = remove_overwritten_init(original, binding)
    assert tvm.ir.structural_hash(lowered["main"]) != before
    assert tvm.ir.structural_hash(original["main"]) == before
    assert tir.analysis.verify_well_formed(lowered)
    other = binding_for(tmp_path, 16, axis, "initialize")
    with pytest.raises(ValueError, match="initializ"):
        remove_overwritten_init(original, other)

    for wrong_lane in (False, True):

        def change(node):
            index = node.indices[0]
            return tir.BufferStore(
                node.buffer,
                tir.const(0 if wrong_lane else 1, "int32"),
                [15 - index if wrong_lane else index],
            )

        body = tir.stmt_functor.ir_transform(fn.body, None, change, ["tir.BufferStore"])
        corrupt = tvm.IRModule({"main": fn.with_body(body)})
        with pytest.raises(ValueError, match="initializ"):
            remove_overwritten_init(corrupt, binding)


def test_independent_tensorized_blocks(tmp_path):
    """One PrimFunc may use two different registered update tiles."""
    entries = [pie.qacc(27, axis) for axis in AXES]
    state = resolve(target(tmp_path, entries))
    bindings = [register(state, e.id) for e in entries]
    a = te.placeholder((27,), "int8", name="x")
    b = te.placeholder((27, 16, 1), "int8", name="w")
    v = te.placeholder((27, 16), "int8", name="p")
    k = te.reduce_axis((0, 27), name="k")
    r = te.reduce_axis((0, 27), name="r")
    left = te.compute(
        (16,),
        lambda i: te.sum(a[k].astype("int32") * b[k, i, 0].astype("int32"), axis=k),
        name="left",
    )
    right = te.compute(
        (16,),
        lambda i: te.sum(v[r, i].astype("int32") * a[r].astype("int32"), axis=r),
        name="right",
    )
    sch = tir.Schedule(te.create_prim_func([a, b, v, left, right]))
    for name, binding in zip(("left", "right"), bindings):
        block = sch.get_block(name)
        outer, _ = sch.get_loops(block)
        sch.decompose_reduction(block, outer)
        sch.tensorize(outer, binding.name)
    generated = tvm.build(sch.mod, target="c").get_source()
    for binding in bindings:
        assert generated.count(binding.artifact.symbol + "(") >= 2
