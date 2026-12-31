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

"""Model-derived, exclusive QNN tails on placed CPU patch panels."""
from dataclasses import replace
import re
import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc, Resources
from leaf_fixtures import x60
from test_x60_patch import ALL, SUB, example


def graph(*, defect=None, change=0, size=8, kernel=3):
    """Repeated filters, different per-axis tails, final-output fan-out and a residual."""
    image = relay.var("x", shape=(1, size, size, 16), dtype="int8")
    weights = relay.const(
        np.arange(kernel * kernel * 256).astype("int8").reshape(kernel, kernel, 16, 16)
    )
    taps = []

    def block(x, offset):
        conv = relay.qnn.op.conv2d(
            x,
            weights,
            relay.const(-7),
            relay.const(0),
            relay.const(0.5),
            relay.const(0.125),
            channels=16,
            kernel_size=(kernel, kernel),
            padding=(1, 0, 1, 2) if kernel == 3 else (0, 0),
            data_layout="NHWC",
            kernel_layout="HWIO",
            out_dtype="int32",
        )
        bias = relay.const(np.arange(16, dtype="int32") + offset + change)
        if defect == "dynamic":
            bias = relay.var("bias" + str(offset), shape=(16,), dtype="int32")
        if defect == "overflow":
            bias = relay.const(np.full(16, 2 ** 31 - 1, dtype="int32"))
        add = relay.nn.bias_add(conv, bias, axis=3)
        if defect in ("raw", "biased"):
            taps.append(conv if defect == "raw" else add)
        scales = np.linspace(0.001, 0.08, 16, dtype="float32")
        wide = defect == "wide" and offset == 33
        out = relay.qnn.op.requantize(
            add,
            relay.const(scales),
            relay.const(0),
            relay.const(0.25),
            relay.const(-3),
            axis=1 if defect == "axis" else 3,
            out_dtype="int32" if wide else "int8",
        )
        return relay.cast(out, "int8") if wide else out

    a = block(image, 1)
    b = block(a, 33)
    result = relay.clip(relay.add(a, b), -100, 100)
    if taps:
        result = relay.Tuple([result, *taps])
    return tvm.IRModule.from_expr(relay.Function(relay.analysis.free_vars(result), result))


def study(
    folder,
    *,
    mode="local",
    family="rvv",
    limit=1 << 20,
    rounding=True,
    discover=True,
    explicit=False,
    update=False,
    nchw=False,
    **kwargs,
):
    entry = x60.kernel(x60.Panel(family, 4, 16, 2), 1)
    if update:
        from leaf_fixtures import updates

        entry = next(k for k in updates.catalog().entries if k.family == family)
    path = folder / "epilogues.json"
    path.write_text(x60.profile("muse_pi_pro", [entry]).to_json())
    target = (
        f"llvm -device=flex_cpu -profile={path} -intrinsics={family} -mabi=lp64d "
        "-num-cores=8 -mattr=+m,+a,+f,+d,+c,+v,+zvl256b -flex-rvv-vlen=256"
    )
    cpus = SUB if family == "ime1" else ALL
    options = {
        name: [
            fc.Implementation(
                patch=fc.PatchPanel(entry.id, mode),
                cpu_ids=mask,
                fuse="bias_requantize" if explicit else None,
            )
        ]
        for name, mask in zip(("call0", "call3"), (SUB, cpus))
    }
    mod = graph(**kwargs)
    if nchw:
        from tvm.driver import flex
        from tvm.flex.dispatch import conv_layout

        report = flex.describe(flex.Model(mod, {}))
        work = report.workloads[report.occurrences[3].workload_id]
        layout = conv_layout(work, "NCHW", "OIHW", "NHWC")
        second = options["call3"][0]
        options["call3"] = [
            replace(second, patch=replace(second.patch, layout=layout, order="IHW"))
        ]
    return fc.extract(
        mod,
        target,
        per_call=options,
        patch_epilogues=discover,
        pass_config={"tir.tflite_double_rounding": rounding},
        numerical="signed-exact",
        protocol="patch-epilogues",
        toolchain="llvm22",
        deployment=fc.CPUDeployment(
            {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes=dict.fromkeys(ALL, 32)
        ),
        resources=Resources("native", 8, limit, {"all": ALL, "ime": SUB}, True),
        affinity_timing="inclusive",
    )


def assignments(ex, fused):
    tasks = {t.id: t for t in ex.study.tasks}
    selected = {}
    for link in ex.links:
        t = tasks[link.task]
        name = link.calls[0]
        if t.schedule != "fixed" or name in selected:
            continue
        if name in ("call0", "call3"):
            if not t.kernel or bool(t.options.get("fusion")) != (name in fused):
                continue
        selected.update(dict.fromkeys(link.calls, t.id))
    assert set(selected) == set(ex.source.preserved)
    return selected


def test_single_id_compatibility(tmp_path):
    ex, _, _ = example(tmp_path, family="rvv", tail="ordinary", rounding=True)
    fac = fc.build_default(ex, patch_epilogue="call0")
    assert len(fac.flex_manifest.invocations) == 2
    assert (
        fc.build_default(ex, replay=fac.flex_manifest, patch_epilogue="call0").flex_manifest
        == fac.flex_manifest
    )


def test_auto_menu_keeps_original_tasks_and_contracts(tmp_path):
    base = study(tmp_path, discover=False)
    ex = study(tmp_path)
    assert base.patch_epilogues == ()
    assert len(ex.patch_epilogues) == 2
    assert all(not e.reason and e.task for e in ex.patch_epilogues)
    before = {t.id: t for t in base.study.tasks}
    after = {t.id: t for t in ex.study.tasks}
    assert before.items() <= after.items()
    assert assignments(base, ()) == assignments(ex, ())
    assert len(after) == len(before) + 2
    choices = assignments(ex, ("call0", "call3"))
    for offer in ex.patch_epilogues:
        t = after[offer.task]
        raw = before[assignments(base, ())[offer.call]]
        assert offer.task == choices[offer.call]
        assert t.options["fusion"]["kind"] == "bias_requantize"
        assert t.execution == raw.execution and t.kernel == raw.kernel
        assert t.private_bytes == raw.private_bytes + 4 * 4 * 16
        assert len(t.bindings) == 3
        assert len(set(choices[c] for c in offer.covered)) == 1
    assert len(fc.convolution_spaces(ex, "call0")) == 2


@pytest.mark.parametrize(
    "changes,why",
    [
        ({"defect": "raw"}, "exclusive"),
        ({"defect": "biased"}, "exclusive"),
        ({"defect": "dynamic"}, "constant"),
        ({"defect": "axis", "size": 16}, "axis|metadata|axes"),
        ({"defect": "overflow"}, "overflow"),
        ({"defect": "wide"}, "int32 to int8"),
        ({"rounding": False}, "rounding"),
        ({"mode": "global"}, "local"),
        ({"nchw": True}, "NHWC"),
        ({"update": True}, "full reduction"),
        ({"limit": 8 * 4 * 144}, "scratch"),
    ],
)
def test_auto_skip_strict_explicit(tmp_path, changes, why):
    ex = study(tmp_path, **changes)
    assert any(not item.task and re.search(why, item.reason) for item in ex.patch_epilogues)
    assert not any(
        t.kernel and t.options.get("fusion") and t.execution.threads == 8 for t in ex.study.tasks
    )
    if why == "scratch":
        assert [o.call for o in ex.patch_epilogues if o.task] == ["call0"]
    assert fc.build_spatial_candidate(ex, assignments(ex, ())).flex_manifest
    with pytest.raises(ValueError, match=why):
        study(tmp_path, explicit=True, discover=False, **changes)


def test_fixed_partial_graph_and_forged_constants(tmp_path):
    ex = study(tmp_path)
    choices = assignments(ex, ("call0",))
    factory = fc.build_spatial_candidate(ex, choices)
    assert [r.call for r in factory.flex_manifest.invocations] == [
        "call0",
        "call3",
        "call4",
        "call5",
        "call6",
        "call7",
    ]
    assert fc.Manifest.from_json(factory.flex_manifest.to_json()) == factory.flex_manifest
    for index in (1, 2, 3, -1):
        changed = dict(ex._primitives)
        for link in ex.links:
            if link.task == choices["call0"]:
                key = link.variant, ex.source.preserved["call0"]
                obj = changed[key]
                args = list(obj.arguments)
                val = args[index].data.numpy()
                args[index] = relay.const((val + 1).astype(val.dtype))
                changed[key] = replace(obj, arguments=tuple(args))
        with pytest.raises(ValueError, match="stale .*operand"):
            fc.build_spatial_candidate(replace(ex, _primitives=changed), choices)


def test_explicit_and_discovery_agree(tmp_path):
    ex = study(tmp_path)
    fixed = study(tmp_path, explicit=True, discover=False)
    assert assignments(fixed, ("call0", "call3")) == assignments(ex, ("call0", "call3"))
    assert [v.task for v in ex.patch_epilogues] == [v.task for v in fixed.patch_epilogues]
