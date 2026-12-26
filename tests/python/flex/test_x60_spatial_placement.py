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

"""Spatial affinity and physical edges survive independent placement and replay."""

from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.driver import flex
from tvm.flex.dispatch import compiler as fc, Resources, conv_layout
from tvm.flex.intrin import x60

ALL = tuple(range(8))
SUB = ALL[:4]
CONTRACTS = (("ime1", SUB), ("rvv", SUB), ("rvv", ALL))


def pair(h=8, n=32):
    def layer(data, c, channels, idx):
        w = np.arange(9 * c * channels, dtype="int8").reshape(3, 3, c, channels)
        return relay.qnn.op.conv2d(
            data,
            relay.const(w + idx),
            relay.const(idx - 7, "int32"),
            relay.const(0, "int32"),
            relay.const(0.1, "float32"),
            relay.const(0.5, "float32"),
            channels=channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=(1, 0, 1, 2),
            data_layout="NHWC",
            kernel_layout="HWIO",
            out_dtype="int32",
        )

    data = relay.var("data", shape=(1, h, h, 17), dtype="int8")
    a = layer(data, 17, 32, 1)
    b = layer(relay.cast(a, "int8"), 32, n, 2)
    return tvm.IRModule.from_expr(relay.Function([data], b))


def extract(
    folder, *, timing="separate", h=8, budget=1 << 20, n=32, contracts=CONTRACTS, **changes
):
    kernels = {
        k: x60.kernel(x60.Panel(k, 4, 16, 2), priority=i) for i, k in enumerate(("rvv", "ime1"), 1)
    }
    profile = folder / "patch-place.json"
    profile.write_text(x60.profile("muse_pi_pro", list(kernels.values())).to_json())
    target = f"llvm -device=flex_cpu -profile={profile} -intrinsics=rvv,ime1 -mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v,+zvl256b -num-cores=8 -flex-rvv-vlen=256 -opt-level=3"
    mod = pair(h, n)
    report = flex.assess(flex.Model(mod, {}), target).report
    work = report.workloads[report.occurrences[-1].workload_id]
    view = conv_layout(work, "NCHW", "OIHW", "NHWC")

    def options(layout=None):
        return [
            fc.Implementation(patch=fc.PatchPanel(kernels[k].id, layout=layout), cpu_ids=cpus)
            for k, cpus in contracts
        ]

    config = dict(
        numerical="signed-exact",
        protocol="spatial-placement",
        toolchain="llvm22",
        resources=Resources("native", 8, budget, {"all": ALL, "ime": SUB}, True),
        deployment=fc.CPUDeployment(
            {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes={c: 32 for c in ALL}
        ),
        per_call={"call0": options(), "call2": options() + options(view)},
        affinity_timing=timing,
    )
    return fc.extract(mod, target, **{**config, **changes})


def candidates(ex, name):
    tasks = {t.id: t for t in ex.study.tasks}
    out = {}
    for link in ex.links:
        t = tasks[link.task]
        if link.calls == (name,) and t.schedule == "fixed" and (t.kernel or name == "call1"):
            out[t.execution.family, t.execution.threads, t.layout.data if t.layout else "NHWC"] = t
    return out


def test_patch_placement(tmp_path):
    ex = extract(tmp_path)
    assert len(ex.edge_tasks) == 1
    a, b = candidates(ex, "call0"), candidates(ex, "call2")
    assert len(a) == 3 and len(b) == 6 and not ex.search_tasks
    assert a["rvv", 8, "NHWC"].tir == a["rvv", 4, "NHWC"].tir
    assert len({t.digest for t in (*a.values(), *b.values())}) == 9
    for task in (*a.values(), *b.values()):
        assert task.options["im2col"]["workers"] == task.execution.threads
        assert not task.use_meta_schedule and task.packing == "im2col"
    (cast,) = candidates(ex, "call1").values()
    assert cast.options["caller_only"] and cast.execution.cpu_ids == (0,)
    for build in (fc.build_default, fc.build_trivial):
        f = build(ex)
        assert [i.call for i in f.flex_manifest.invocations] == ["call0", "call1", "call2"]


def test_placement_boundaries(tmp_path):
    for changes, reason in [
        ({"budget": 100}, "scratch"),
        ({"contracts": [("ime1", ALL)]}, "eligible|CPU"),
        ({"contracts": [("rvv", (1, 0, 2, 3))]}, "caller"),
        ({"tune_panels": True}, "panel"),
        ({"deployment": None, "affinity_timing": None}, "deployment"),
        ({"affinity_timing": None}, "affinity_timing"),
    ]:
        with pytest.raises(ValueError, match=reason):
            extract(tmp_path, **changes)
    for invalid in [dict(kernel="x"), dict(qnn="direct"), dict(im2col=fc.Im2Col("global"))]:
        with pytest.raises(ValueError, match="patch"):
            fc.Implementation(patch=fc.PatchPanel("x"), **invalid)


def candidate(ex):
    return {
        "call0": candidates(ex, "call0")["ime1", 4, "NHWC"].id,
        "call1": next(iter(candidates(ex, "call1").values())).id,
        "call2": candidates(ex, "call2")["rvv", 8, "NCHW"].id,
    }


@pytest.mark.parametrize("changes", [dict(h=9), dict(n=17)])
def test_bad_tiles_allow_controls_only(tmp_path, changes):
    ex = extract(tmp_path, **changes)
    with pytest.raises(ValueError, match="panel"):
        fc.build_spatial_candidate(ex, candidate(ex))
    f = fc.build_default(ex)
    assert len(f.flex_manifest.invocations) == 3


def test_candidate_guards(tmp_path):
    ex = extract(tmp_path)
    proposed = candidate(ex)
    for invalid in [dict(call0="missing"), dict(unknown="unknown"), dict(call2=proposed["call0"])]:
        with pytest.raises(ValueError, match="task|call"):
            fc.build_spatial_candidate(ex, {**proposed, **invalid})
    with pytest.raises(ValueError, match="call"):
        fc.build_spatial_candidate(ex, {"call0": proposed["call0"]})
    origin = next(l for l in ex.links if l.task == proposed["call2"])
    sites = dict(ex._primitives)
    key = (origin.variant, ex.source.preserved["call2"])
    before = sites[key]
    args = before.arguments
    sites[key] = replace(before, arguments=(*args[:-1], relay.const(args[-1].data.numpy() + 1)))
    with pytest.raises(ValueError, match="stale patch operands"):
        fc.build_spatial_candidate(replace(ex, _primitives=sites), proposed)


def trial(ex, t, us, **kw):
    return fc.observe(ex, t.id, run_secs=[us * 1e-6], correct=True, launch_ok=True, **kw)


def bind(ex, a, b, us):
    return fc.observe_transition(ex, a and a.id, b and b.id, run_secs=[us * 1e-6], affinity_ok=True)


@pytest.mark.parametrize("timing", ["inclusive", "separate"])
def test_joint_graph(tmp_path, timing):
    ex = extract(tmp_path, timing=timing)
    a = candidates(ex, "call0")["ime1", 4, "NHWC"]
    b = candidates(ex, "call2")
    slow = b["ime1", 4, "NHWC"]
    fast = b["rvv", 8, "NCHW"]
    (cast,) = candidates(ex, "call1").values()
    (view,) = ex.edge_tasks
    obs = [trial(ex, cast, 1)]
    switches = [bind(ex, fast, None, 2), bind(ex, slow, None, 2)]
    if timing == "inclusive":
        obs.extend(
            [
                trial(ex, a, 12, incoming=fc.UNBOUND),
                trial(ex, fast, 6, incoming=a.id),
                trial(ex, slow, 10, incoming=a.id),
            ]
        )
    else:
        obs.extend([trial(ex, a, 10), trial(ex, fast, 3), trial(ex, slow, 9)])
        switches.extend([bind(ex, None, a, 2), bind(ex, a, fast, 3), bind(ex, a, slow, 1)])

    def select(conversions=None, transitions=switches):
        return fc.select_graph(ex, obs, conversion_us=conversions, transitions=transitions)

    assert select().calls["call2"].task == slow.id
    assert select({view: 6}).total_us == pytest.approx(25)
    assert select({view: 1}, switches[1:]).calls["call2"].task == slow.id
    with pytest.raises(ValueError, match="conversion"):
        select({"wrong": 1})
    with pytest.raises(ValueError, match="conversion"):
        select(1)
    pick = select({view: 1})
    assert pick.total_us == pytest.approx(22)
    assert pick.calls["call2"].spatial.layout.data == "NCHW"
    assert (
        pick.calls["call2"].execution.cpu_ids == ALL
        and pick.calls["call0"].execution.cpu_ids == SUB
    )
    assert pick.charges[view] == 1 and len(pick.charges) == (2 if timing == "inclusive" else 4)
    restored = fc.GraphSelection.from_json(pick.to_json())
    restored.check_runtime()
    f = fc.build(ex, restored)
    measured = fc.build_spatial_candidate(ex, candidate(ex))
    assert f.get_graph_json() == measured.get_graph_json()
    assert [i.code for i in measured.flex_manifest.invocations] == [
        i.code for i in f.flex_manifest.invocations
    ]
    assert all(i.record is None for i in measured.flex_manifest.invocations)
    assert [i.call for i in f.flex_manifest.invocations] == ["call0", "call1", None, "call2"]
    assert f.flex_manifest.invocations[2].task == view
    with pytest.raises(ValueError):
        fc.build(ex, replace(restored, prices=replace(pick.prices, conversions={view: 10})))
    with pytest.raises(ValueError):
        fc.build(ex, replace(restored, prices=replace(pick.prices, conversions={"wrong": 1})))
    with pytest.raises(ValueError):
        fc.build(replace(ex, affinity_timing=None), restored)
