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

"""Model-derived, bounded PIE choices and per-source winner selection."""

import pytest
from tvm.driver import flex
from leaf_fixtures import proposed
from test_crt_qnn import conv
from qnn_fixtures import dense_chain


def describe(mod):
    return flex.describe(flex.Model(mod, {}), tflite_double_rounding=True)


def spatial(c=64, n=64, k=3):
    return describe(conv(c, k, 1, (1, 1, 0, 2), 9, n=n)[0])


def test_fused_policy():
    menu = proposed(spatial(), workers=2, scratch_bytes=20480, hardware_limit=4095)
    opts = menu.per_call["call0"]
    assert {p.launch for p in opts} == {0, 2}
    assert {p.kind for p in opts} == {"scalar", "dot", "channels", "positions"}
    assert all(p.impl.fuse == "bias_requantize" and p.impl.qnn == "direct" for p in opts)
    assert len({p.impl.to_json() for p in opts}) == 14
    position = [p for p in opts if p.kind == "positions"]
    assert {p.mode for p in position} == {"sw", "hw"}
    for p in position:
        assert p.k == 576 and p.private == 16 * 576 + 15 + 76 + 143
        assert p.impl.crt.requantize == "pie_vector"
        assert p.impl.crt.pack_input == "pie_zip"
        assert p.factors == (1, 2, 8)
        entry = menu.profile.catalog.get(p.impl.crt.kernel)
        assert ("pie_hwloop" in entry.requirements.extensions) == (p.mode == "hw")
    lower = proposed(spatial(), workers=2, scratch_bytes=18899)
    assert not any(p.mode == "hw" for p in lower.per_call["call0"])
    assert not any(p.kind == "positions" and p.launch for p in lower.per_call["call0"])
    assert any(p.kind == "positions" and p.launch and p.reason == "scratch" for p in lower.points)
    assert any(p.mode == "hw" and p.reason == "disabled" for p in lower.points)


def test_tails_and_exclusivity():
    base = proposed(spatial(3, 24), workers=2, scratch_bytes=4096, hardware_limit=4095)
    live = base.per_call["call0"]
    assert any(p.kind == "positions" and p.impl.crt.pack_input is None for p in live)
    assert all(p.mode != "hw" and p.kind != "channels" for p in live)
    assert any(p.kind == "channels" and p.reason == "channel" for p in base.points)
    bad = proposed(describe(dense_chain(expose="input")[0]), workers=1)
    assert not bad.per_call and any("exclusive" in p.reason for p in bad.points)
    for kw in [dict(hardware_limit=0), dict(workers=3), dict(scratch_bytes=-1)]:
        with pytest.raises(ValueError):
            proposed(spatial(), **kw)


def test_select_each_call():
    menu = proposed(spatial(), workers=2, scratch_bytes=20480, hardware_limit=4095)
    observed = [
        (p, f, [4.1, 2.0, 4.0] if p.mode != "hw" else [1.0, 11.0, 1.1])
        for p in menu.per_call["call0"]
        for f in p.factors
    ]
    win = next(
        i for i, (p, f, _) in enumerate(observed) if p.mode == "sw" and p.launch == 2 and f == 8
    )
    p, f, _ = observed[win]
    observed[win] = p, f, [2.4]
    assert menu.select("call0", observed, workers=2) == (p, f)
    hp, _ = menu.select("call0", observed, workers=1, hardware=True)
    assert hp.mode == "hw" and hp.launch == 0
    assert menu.select("call0", observed, workers=1)[0].launch == 0
    for bad in [
        observed[1:],
        observed + observed[:1],
        observed + [(p, 7, [1.0])],
        observed + [(p, 8, [float("nan")])],
    ]:
        with pytest.raises(ValueError):
            menu.select("call0", bad, workers=2)


def test_mismatched_library_never_hides_a_compatible_fixed_tile():
    from dataclasses import replace
    from tvm.flex.dispatch import compiler as fc
    from leaf_fixtures import pie

    p = pie.templates()
    # Full-span dots are normally preferred here. A missing library or a
    # damaged loop contract may not suppress the legal repeated fixed dot.
    def damage(entry):
        if entry.options.loop is None:
            return entry
        return replace(entry, leaf=replace(entry.leaf, step=0, prefix=0, identity="0" * 64))

    p = replace(p, catalog=replace(p.catalog, entries=tuple(map(damage, p.catalog.entries))))
    policy = fc.CRTPolicy(allow_hardware=True)
    design = fc.crt_design(spatial(), p, scratch_bytes=20480, policy=policy)
    assert any(point.kernel == "pie_i8_dot16" for point in design.per_call["call0"])
    assert any(point.reason and "loop" in point.reason for point in design.points)


def test_policy_is_independent_of_unroll_factors():
    from tvm.flex.dispatch import compiler as fc

    menu = proposed(spatial(3, 24), scratch_bytes=20480, scalar_factors=(1, 3, 7))
    scalar = next(p for p in menu.per_call["call0"] if p.kind == "scalar")
    assert scalar.factors == (1, 3)
    with pytest.raises(ValueError):
        fc.CRTPolicy(dot_factors=(0,))
