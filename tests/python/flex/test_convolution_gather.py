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

"""Hold physical patches constant across native convolution scheduling paths."""
import numpy as np
import pytest
import tvm
from tvm import tir
from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.compiler import patch_panel

from test_x60_patch import example, host_module


def patch_nest(func):
    """Locate the original image access rather than matching generated variable names."""
    x = func.buffer_map[func.params[0]]
    stack = []
    matches = []

    def enter(node):
        if isinstance(node, tir.For):
            stack.append(node)
        if isinstance(node, tir.BufferLoad) and node.buffer.data.same_as(x.data):
            matches.append(tuple(stack))

    def leave(node):
        if isinstance(node, tir.For):
            stack.pop()

    tir.stmt_functor.ir_transform(func.body, enter, leave)
    (nest,) = matches
    assert nest[0].kind == tir.ForKind.PARALLEL
    return nest


def read_patches(func, width):
    """Instrument just the actual gather, exposing padding even if B has zero tails."""
    x = func.buffer_map[func.params[0]]
    worker, group, patch, *_ = patch_nest(func)
    tiles = int(group.extent)
    size = int(patch.extent) * width
    dst = tir.decl_buffer((int(worker.extent) * tiles * size,), "int8", name="observed")
    start = (worker.loop_var * tiles + group.loop_var) * size

    def observe(node):
        if isinstance(node, tir.BufferStore):
            (index,) = node.indices
            return tir.BufferStore(dst, node.value, [start + index])

    body = tir.stmt_functor.ir_transform(patch, None, observe, ["tir.BufferStore"])
    for loop in (group, worker):
        body = tir.For(loop.loop_var, loop.min, loop.extent, tir.ForKind.SERIAL, body)
    return tir.PrimFunc([x, dst], body).with_attr("global_symbol", "inspect_patch")


def setup(tmp_path, **kwargs):
    ex, panel, w = example(tmp_path, independent=True, n=32, **kwargs)
    (task,) = [t for t in ex.study.tasks if t.kernel]
    (space,) = fc.convolution_spaces(ex, "call0", task_ids=(task.id,))
    mod = ex.tasks[task.id].dispatched[0]
    fixed = patch_panel.lower(ex, task, mod, task.execution.cpu_ids)["main"]
    points = space.candidates()
    assert points
    for p in points:
        assert p.task == task.id and p.access == "local" and p.private_bytes == task.private_bytes
    return ex, task, panel, w, fixed, [space.lower(p)["main"] for p in points]


CASES = [
    # 27 spatial lanes, five K alignment lanes. Signed edge values are distinct from zero.
    ("ime1", 3, 3, 2, (1, 2, 1, 0), (1, 1), -17, "HWI", "NHWC"),
    ("rvv", 6, 3, 2, (3, 0, 1, 2), (2, 1), 23, "IHW", "NCHW"),
    ("ime1", 11, 1, 2, (0, 0, 0, 0), (1, 1), -128, "HWI", "NHWC"),
    ("rvv", 24, 1, 2, (0, 0, 0, 0), (1, 1), 0, "HWI", "NHWC"),
    ("rvv", 10, 3, 1, (0, 2, 2, 0), (1, 1), 127, "HWI", "NCHW"),
    ("ime1", 3, 3, 1, (2, 1, 0, 1), (1, 1), -45, "IHW", "NHWC"),
]


@pytest.mark.parametrize("family,c,kh,stride,pad,dilation,zp,order,layout", CASES)
def test_fixed_and_scheduled_patch_bytes(
    tmp_path, family, c, kh, stride, pad, dilation, zp, order, layout
):
    ex, t, panel, w, fixed, scheduled = setup(
        tmp_path,
        family=family,
        channels=c,
        kh=kh,
        stride=stride,
        padding=pad,
        dilation=dilation,
        activation_zp=zp,
        order=order,
        source_layout=layout,
    )
    rng = np.random.default_rng(7413)
    x = rng.integers(-128, 128, (1, 8, 8, c), dtype="int8")
    physical = x.transpose(0, 3, 1, 2).copy() if layout == "NCHW" else x
    top, left, bottom, right = pad
    dy, dx = dilation
    full = np.pad(x, ((0, 0), (top, bottom), (left, right), (0, 0)), constant_values=zp)
    windows = np.lib.stride_tricks.sliding_window_view(
        full, (dy * (kh - 1) + 1, dx * (kh - 1) + 1), axis=(1, 2)
    )[:, ::stride, ::stride, :, ::dy, ::dx]
    expected = np.einsum("byxihw,hwio->byxo", windows.astype("int64") - zp, w.astype("int64"))
    values = windows if order == "IHW" else windows.transpose(0, 1, 2, 4, 5, 3)
    values = values.reshape(-1, kh * kh * c)
    k = (values.shape[1] + panel.step - 1) // panel.step * panel.step
    patches = np.pad(values, ((0, 0), (0, k - values.shape[1])))
    variant = next(v for v in ex.study.variants if any(step.task == t.id for step in v.steps))
    _, b, corr = ex._constant_operands(variant.id, ex.source.preserved["call0"], t)
    matrix = w.transpose(*(list(map("HWIO".index, "O" + order)))).reshape(32, -1)
    aligned = np.pad(matrix, ((0, 0), (0, k - matrix.shape[1])))
    np.testing.assert_array_equal(b, aligned.reshape(2, 16, -1, panel.step).transpose(0, 2, 1, 3))
    np.testing.assert_array_equal(corr, -zp * matrix.astype("int64").sum(axis=1))
    inner = (kh, kh, c) if order == "HWI" else (c, kh, kh)
    for i, func in enumerate([fixed, *scheduled]):
        dest = tvm.nd.array(np.full(patches.size, 77, "int8"))
        tvm.build(read_patches(func, k), target="llvm")(tvm.nd.array(physical), dest)
        np.testing.assert_array_equal(dest.numpy().reshape(patches.shape), patches)
        # Keep a distinct module per emitted schedule. No RISC-V instruction runs on the host.
        path = tmp_path / str(i)
        path.mkdir()
        mod = host_module(path, panel, func)
        out = tvm.nd.empty(expected.shape, "int32")
        mod["check_patch"](*map(tvm.nd.array, (physical, b, corr)), out)
        np.testing.assert_array_equal(out.numpy(), expected)
        assert tuple(map(int, func.attrs["tir.cpu_affinity"])) == tuple(t.execution.cpu_ids)
        loops = patch_nest(func)
        assert tuple(int(k.extent) for k in loops[3:]) == inner
        tvm.ir.assert_structural_equal(patch_nest(fixed)[2], loops[2], map_free_vars=True)


@pytest.mark.parametrize("family", ["ime1", "rvv"])
def test_strided_panel_has_bounded_region_and_declared_stride(tmp_path, family):
    """The last tile starts inside a row. Its final row stops at the last output."""
    _, _, panel, _, _, scheduled = setup(tmp_path, family=family, channels=16, stride=2)
    for func in scheduled:
        calls = []

        def collect(node):
            if isinstance(node, tir.Call) and node.op.name == "tir.call_extern":
                if node.args[0].value == panel.symbol:
                    calls.append(node.args)

        tir.stmt_functor.post_order_visit(func.body, collect)
        assert calls
        result = func.buffer_map[func.params[-1]]
        channels = int(result.shape[-1])
        for _, _, _, dest, reduction, stride in calls:
            assert dest.op.name == "tir.tvm_access_ptr"
            assert dest.args[1].same_as(result.data) and int(dest.args[4]) == 2
            span = int(dest.args[3])
            assert span == (panel.m - 1) * channels + panel.n
            assert channels - panel.n + span == panel.m * channels
            assert int(stride) == channels
            assert reduction.dtype == stride.dtype == "int64"
