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

"""Checked QACC panel allocations, offline weights and full C/CRT execution."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.driver import flex
from tvm.flex.dispatch import compiler as fc
from tvm.flex.intrin import pie

from crt_fixtures import code, compiled, esp_assembly
from qnn_fixtures import DOUBLE, FUSE
from test_crt_qnn import choose, conv


def menu_for(mod, limit=8192, **kwargs):
    report = flex.describe(flex.Model(mod, {}))
    return fc.pie_menu(report, workers=2, scratch_bytes=limit, direct_qnn=True, qacc=True, **kwargs)


def extract(tmp_path, mod, menu, opts, profile=None):
    if profile is None:
        profile = menu.profile
    path = tmp_path / "p4.json"
    path.write_text(profile.to_json())
    return fc.extract(
        mod,
        f"c -device=flex_cpu -profile={path} -intrinsics=pie -num-cores=2",
        per_call={"call0": opts},
        resources=menu.resources,
        numerical="signed-int8-acc32",
        toolchain="esp-gcc",
        protocol="p4-test",
        pass_config=DOUBLE,
        runtime=relay.backend.Runtime("crt", {"system-lib": True}),
        executor=relay.backend.Executor("aot"),
    )


def option(menu, lanes, launch, method="local", fused=True):
    (point,) = [
        p
        for p in menu.points
        if p.mode == "qacc_" + lanes
        and p.launch == launch
        and p.method == method
        and p.reason is None
    ]
    (impl,) = [
        i
        for i in menu.per_call["call0"]
        if i.crt.kernel == point.kernel and i.crt.launch == launch and i.crt.method == method
    ]
    return replace(impl, fuse=FUSE) if fused else impl


@pytest.mark.parametrize(
    "axis,launch,c,k,stride,pad,n,split",
    [
        ("channels", 0, 3, 3, 1, (1, 1, 1, 1), 16, False),
        ("channels", 2, 16, 3, 2, (0, 0, 1, 1), 32, False),
        ("channels", 1, 3, 3, 1, (1, 1, 1, 1), 16, True),
        ("positions", 2, 3, 3, 1, (1, 1, 1, 1), 7, False),
        ("positions", 1, 16, 3, 1, (1, 1, 1, 1), 32, False),
        ("positions", 0, 3, 3, 1, (1, 2, 0, 1), 17, True),
    ],
)
@pytest.mark.parametrize("mode", ["update", "initialize"])
def test_spatial_qacc(tmp_path, axis, launch, c, k, stride, pad, n, split, mode):
    mod, x, expected = conv(c, k, stride, pad, -9, n=n, point=-27, split=split)
    menu = menu_for(mod, qacc_reduction=mode)
    impl = option(menu, axis, launch, fused=not split)
    ex = extract(tmp_path, mod, menu, [impl])
    task, mapping = choose(ex)
    reduction = c * k * k
    assert task.packing == ("CRT-KN16" if axis == "channels" else "CRT-OK")
    assert task.private_bytes == 76 + 15 + reduction * (16 if axis == "positions" else 1)
    if not split:
        assert task.options["q31"] == "double_mulhsu_v1"
    link = next(v for v in ex.links if v.task == task.id)
    weight = ex.constant_inputs(link)[1]
    raw = mod["main"].body
    if not split:
        raw = raw.args[0].args[0]
    rows = raw.args[1].data.numpy().transpose(3, 0, 1, 2).reshape(n, reduction)
    if axis == "channels":
        rows = (
            rows.reshape(n // 16, 16, reduction)
            .transpose(0, 2, 1)
            .reshape(n // 16, reduction, 16, 1)
        )
    np.testing.assert_array_equal(weight, rows)
    factory = fc.build_crt_candidate(ex, mapping)
    source = code(tmp_path, factory)
    assert "esp.vmulas.s8.qacc" in source and "TVMBackendAllocWorkspace" not in source
    assert ("esp.ld.qacc" in source) == (mode == "update")
    assert ("int32_t zero =" in source) == (mode == "update")
    compiled(tmp_path, factory, x, expected, launch)
    obs = fc.observe(ex, task.id, correct=True, launch_ok=True, run_secs=[1e-5])
    plan = fc.select_graph(ex, [obs])
    assert plan.calls["call0"].crt == impl.crt
    assert plan.peak_bytes >= task.private_bytes * max(1, launch)


@pytest.mark.parametrize(
    "method,axis", [("direct", "channels"), ("local", "channels"), ("local", "positions")]
)
def test_dense_reduction_and_position_tail(tmp_path, method, axis):
    rng = np.random.default_rng(42)
    x = rng.integers(-128, 128, (33, 27), dtype="int8")
    w = rng.integers(-128, 128, (32, 27), dtype="int8")
    data = relay.var("x", shape=x.shape, dtype="int8")
    mod = tvm.IRModule.from_expr(relay.nn.dense(data, relay.const(w), out_dtype="int32"))
    menu = menu_for(mod)
    ex = extract(tmp_path, mod, menu, [option(menu, axis, 2, method, False)])
    task, mapping = choose(ex)
    expected = x.astype("int32") @ w.astype("int32").T
    compiled(tmp_path, fc.build_crt_candidate(ex, mapping), x, expected, 2)
    if method == "direct":
        assert task.private_bytes == 76


def test_pointwise_strides_and_rv32(tmp_path):
    mod, x, expected = conv(16, 1, 2, (0, 0, 0, 0), -17, n=32)
    menu = menu_for(mod)
    ex = extract(tmp_path, mod, menu, [option(menu, "channels", 2, "direct")])
    _, mapping = choose(ex)
    factory = fc.build_crt_candidate(ex, mapping)
    compiled(tmp_path, factory, x, expected, 2)
    asm = esp_assembly(tmp_path, factory)
    assert "esp.vmulas.s8.qacc" in asm and "mulhsu" in asm
    assert "esp.lp." not in asm


def test_scratch_geometry_replay_and_mismatched_entry(tmp_path):
    mod = conv(3, 3, 1, (1, 1, 1, 1), -13, n=16)[0]
    exact = 2 * (16 * 27 + 15 + 76)
    menu = menu_for(mod, exact)
    x = option(menu, "positions", 2)
    small = menu_for(mod, exact - 1)
    assert any(
        p.mode == "qacc_positions"
        and p.method == "local"
        and p.reason == "scratch"
        and p.launch == 2
        for p in small.points
    )
    with pytest.raises(ValueError, match="scratch"):
        extract(tmp_path, mod, small, [x], menu.profile)
    wrong = pie.qacc(28, "positions")
    with pytest.raises(ValueError, match="reduction"):
        extract(
            tmp_path,
            mod,
            menu,
            [replace(x, crt=replace(x.crt, kernel=wrong.id))],
            pie.profile([wrong], workers=2),
        )
    with pytest.raises(ValueError, match="local"):
        extract(tmp_path, mod, menu, [replace(x, crt=replace(x.crt, method="direct"))])
    ex = extract(tmp_path, mod, menu, [x])
    task, _ = choose(ex)
    from tvm.flex.dispatch.compiler.crt_lower import lower

    with pytest.raises(ValueError, match="stale CRT"):
        lower(ex, replace(task, private_bytes=0), ex.tasks[task.id].dispatched[0])
    with pytest.raises(ValueError):
        menu_for(mod, packed_controls=1)


def test_partial_channels_and_too_few_independent_tiles(tmp_path):
    mod = conv(3, 3, 2, (1, 1, 1, 1), -13, n=7)[0]
    menu = menu_for(mod)
    assert all(p.reason for p in menu.points if p.mode == "qacc_channels")
    assert all(p.reason for p in menu.points if p.mode == "qacc_positions" and p.launch == 2)
    broken = pie.qacc(27, "channels")
    with pytest.raises(ValueError, match="channel"):
        extract(
            tmp_path,
            mod,
            menu,
            [
                fc.Implementation(
                    qnn="direct", fuse=FUSE, crt=fc.CRTContraction("local", 0, broken.id)
                )
            ],
            pie.profile([broken], workers=2),
        )
