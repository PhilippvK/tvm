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

"""Closed signed fixed-point joins in the fixed CRT replay path."""

from dataclasses import replace

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.driver import flex
from tvm.flex.dispatch import compiler as fc

from crt_fixtures import code, compiled, extract, widths


def model(
    *, fanout=False, broadcast=False, gap=False, rounding=True, shift=20, dynamic=False, swap=False
):
    a = relay.var("a", shape=(1, 3, 5), dtype="int8")
    b = relay.var("b", shape=(1, 3, 1 if broadcast else 5), dtype="int8")

    def scale(x, src, dst, zp=0, dtype="int32"):
        return relay.qnn.op.requantize(
            x,
            relay.const(src, "float32"),
            relay.const(0),
            relay.const(dst, "float32"),
            relay.const(zp),
            out_dtype=dtype,
        )

    def branch(x, zp, src):
        offset = relay.subtract(relay.cast(x, "int32"), zp)
        return scale(relay.multiply(offset, relay.const(1 << shift)), src, 0.5)

    z = relay.var("z", shape=(), dtype="int32") if dynamic else relay.const(-5)
    lhs = branch(a, z, 0.25)
    rhs = branch(relay.negative(b) if gap else b, relay.const(4), 0.125)
    if swap:
        lhs, rhs = rhs, lhs
    y = scale(relay.add(lhs, rhs), 0.5 / (1 << shift), 0.25, -8, "int8")
    result = relay.clip(y, -104, 100)
    if fanout:
        result = relay.Tuple([result, lhs])
    mod = tvm.IRModule.from_expr(result)
    return mod.with_attr("tir.tflite_double_rounding", True) if rounding else mod


def offers(mod):
    return fc.crt_residual_menu(flex.describe(flex.Model(mod, {})))


def mapping(ex, launch):
    base = next(v for v in ex.study.variants if v.control == "default")
    selected = {c: step.task for step in base.steps for c in step.calls}
    (task,) = [
        t for t in ex.study.tasks if t.options.get("crt_residual", {}).get("launch") == launch
    ]
    step = next(s for v in ex.study.variants for s in v.steps if s.task == task.id)
    selected.update(dict.fromkeys(step.calls, task.id))
    return selected


@pytest.mark.parametrize(
    "bad",
    [
        {"fanout": True},
        {"broadcast": True},
        {"rounding": False},
        {"shift": 19},
        {"dynamic": True},
    ],
)
def test_keep_default_on_ineligible_graph(bad):
    assert offers(model(**bad)) == {}


@pytest.mark.parametrize("gap", [False, True])
def test_crt_residual_replay(tmp_path, gap):
    mod = model(gap=gap)
    menu = offers(mod)
    assert list(menu) == ["call0"]
    assert [o.residual.launch for o in menu["call0"]] == [0, 2]
    ex = extract(tmp_path, mod, menu)
    assert len(fc.build_default(ex).flex_manifest.invocations) == 11 + int(gap)
    for launch in (0, 2):
        paths = mapping(ex, launch)
        factory = fc.build_crt_candidate(ex, paths)
        record = fc.Manifest.from_json(factory.flex_manifest.to_json())
        assert len(record.invocations) == 1 + int(gap)
        fused = record.invocations[-1]
        assert fused.residual.launch == launch
        assert fused.residual.cpu_ids == ((0, 1) if launch else (0,))
        assert fused.residual.scratch_bytes == 0
        assert fused.residual.zero_points == (-5, 4, -8)
        assert fused.residual.scales == (0.25, 0.125, 0.25)
        assert fused.residual.clip == (-104, 100)
        assert len(fused.covered) == 11 and ("call4" in fused.covered) != gap
        assert len(fused.inputs) == 2
        text = code(tmp_path, factory)
        assert widths(text) == ([2] if launch else [])
        assert "TVMBackendAllocWorkspace" not in text and "esp.vmulas" not in text
        with pytest.raises(ValueError, match="inconsistent"):
            fc.build_crt_candidate(ex, {**paths, "call1": "wrong"})
        with pytest.raises(ValueError, match="rounding|policy"):
            fc.build_crt_candidate(
                replace(ex, config={**ex.config, "tir.tflite_double_rounding": False}), paths
            )


def test_illegal_descriptors_and_explicit_bad_graph(tmp_path):
    with pytest.raises(ValueError, match="launch"):
        fc.CRTResidual(3)
    with pytest.raises(ValueError, match="residual"):
        fc.Implementation(residual=fc.CRTResidual(), kernel="other")
    with pytest.raises(ValueError, match="residual"):
        extract(tmp_path, model(fanout=True), offers(model()))
    with pytest.raises(ValueError, match="residual"):
        extract(
            tmp_path,
            model(),
            {**offers(model()), "call1": (fc.Implementation(residual=fc.CRTResidual()),)},
        )


def test_stale_operands_and_pool(tmp_path):
    mod = model()
    with pytest.raises(ValueError, match="threads"):
        extract(tmp_path, mod, offers(mod), workers=1)
    report = flex.describe(flex.Model(mod, {}))
    menu = fc.crt_residual_menu(report, launches=(0,))
    ex = extract(tmp_path, mod, menu, workers=1)
    picks = mapping(ex, 0)
    factory = fc.build_crt_candidate(ex, picks)
    (inv,) = factory.flex_manifest.invocations
    assert inv.residual.launch == 0 and inv.residual.cpu_ids is None
    with pytest.raises(ValueError, match="residual"):
        replace(inv, residual=replace(inv.residual, scratch_bytes=1))
    bodies = dict(ex._primitives)
    key = "graph.option1", "call0"
    bodies[key] = replace(bodies[key], arguments=bodies[key].arguments[::-1])
    with pytest.raises(ValueError, match="residual operands"):
        fc.build_crt_candidate(replace(ex, _primitives=bodies), picks)


@pytest.mark.parametrize("launch", [0, 2])
@pytest.mark.parametrize("swap", [False, True])
def test_odd_tail_negative_ties_clips(tmp_path, launch, swap):
    a = np.array(
        [-128, -111, -3, -5, -4, -5, -3, -5, -6, -6, -6, 50, 80, 110, 127], "int8"
    ).reshape(1, 3, 5)
    b = np.array([-128, -7, -1, 1, 1, 3, 1, 5, 6, 7, 9, 23, 100, 100, 127], "int8").reshape(a.shape)
    # The input multipliers are exactly representable. Round the final half
    # steps away from zero before applying the output zero point and clip.
    twice = 2 * (a.astype("int32") + 5) + b.astype("int32") - 4
    expected = (np.sign(twice) * ((np.abs(twice) + 1) // 2) - 8).clip(-104, 100).astype("int8")
    mod = model(swap=swap)
    ex = extract(tmp_path, mod, offers(mod))
    factory = fc.build_crt_candidate(ex, mapping(ex, launch))
    # IRModule.from_expr orders its free inputs by first visit.
    inputs = (b, a) if swap else (a, b)
    (inv,) = factory.flex_manifest.invocations
    assert inv.residual.zero_points == ((4, -5, -8) if swap else (-5, 4, -8))
    compiled(tmp_path, factory, inputs, expected, launch)
    with pytest.raises(ValueError, match="fixed build_crt_candidate"):
        fc.select_graph(ex, [])
