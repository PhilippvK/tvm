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


"""Spatial placement through a quantized branch, a residual join and serial tails."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import tvm
from tvm import relay, tir
from tvm.flex.dispatch import compiler as fc, Resources
from tvm.flex.dispatch.compiler.affinity import check_lowered
from leaf_fixtures import x60
from test_x60_spatial_placement import ALL, SUB, pair


def residual(*, unknown=False, prefix=False):
    func = pair()["main"]
    a = func.body.args[0].args[0]
    if prefix:
        a = relay.Call(a.op, [relay.clip(a.args[0], -120, 120), *a.args[1:]], a.attrs)
    bias = relay.nn.bias_add(a, relay.const(np.arange(32, dtype="int32")), axis=3)
    mid = relay.qnn.op.requantize(
        bias,
        relay.const(np.full(32, 0.05, dtype="float32")),
        relay.const(0, "int32"),
        relay.const(0.25, "float32"),
        relay.const(-3, "int32"),
        axis=3,
        out_dtype="int8",
    )
    right = relay.Call(func.body.op, [mid, *func.body.args[1:]], func.body.attrs)
    join = relay.add(a, right)
    result = relay.abs(join) if unknown else relay.clip(join, -999, 999)
    return tvm.IRModule.from_expr(relay.Function(func.params, result))


def extract(folder, *, unknown=False, prefix=False, timing="inclusive", first=SUB):
    kernels = [
        x60.kernel(x60.Panel(key, 4, 16, 2), priority=i) for i, key in enumerate(("ime1", "rvv"), 1)
    ]
    path = folder / "dag.json"
    path.write_text(x60.profile("muse_pi_pro", kernels).to_json())
    target = (
        f"llvm -device=flex_cpu -profile={path} -intrinsics=rvv,ime1 -mabi=lp64d "
        "-mattr=+m,+a,+f,+d,+c,+v,+zvl256b -num-cores=8 -flex-rvv-vlen=256"
    )
    calls = {
        f"call{i+int(prefix)}": [fc.Implementation(patch=fc.PatchPanel(k.id), cpu_ids=mask)]
        for i, k, mask in zip((0, 3), kernels, (first, ALL))
    }
    return fc.extract(
        residual(unknown=unknown, prefix=prefix),
        target,
        per_call=calls,
        numerical="signed-exact",
        protocol="residual-placement",
        toolchain="llvm22",
        deployment=fc.CPUDeployment(
            {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes=dict.fromkeys(ALL, 32)
        ),
        resources=Resources("native", 8, 1 << 20, {"all": ALL, "ime": SUB}, True),
        affinity_timing=timing,
    )


def chosen(ex):
    tasks = {t.id: t for t in ex.study.tasks}
    selected = {}
    for link in ex.links:
        (name,) = link.calls
        t = tasks[link.task]
        if bool(t.kernel) == (name in ("call0", "call3")):
            selected[name] = t.id
    return selected


def test_serial_companions_around_real_native_traces(tmp_path):
    ex = extract(tmp_path)
    assignments = chosen(ex)
    tasks = {t.id: t for t in ex.study.tasks}
    assert len(assignments) == 6
    points = {}
    for call, key in assignments.items():
        t = tasks[key]
        if t.kernel:
            (space,) = fc.convolution_spaces(ex, call, task_ids=[key], seed=7)
            points[call] = space.candidates()[0]
        else:
            assert t.execution.cpu_ids == (0,) and t.options["caller_only"]
    for f in (
        fc.build_spatial_candidate(ex, assignments),
        fc.build_convolution_candidate(ex, assignments, schedules=points),
    ):
        inv = f.flex_manifest.invocations
        assert [x.call for x in inv] == [f"call{i}" for i in range(6)]
        assert [e.source for e in inv[4].inputs] == ["call0", "call3"]
        for i, row in enumerate(inv):
            (fn,) = f.function_metadata[row.symbol].tir_primfuncs.values()
            expected = {0: SUB, 3: ALL}.get(i, ())
            assert tuple(map(int, fn.attrs.get("tir.cpu_affinity", ()))) == expected
            assert fn.script().count("T.parallel") == int(bool(expected))
    with pytest.raises(ValueError, match="fixed|pricing"):
        fc.select_graph(ex, [])


@pytest.mark.parametrize(
    "spec,reason",
    [
        ({"prefix": True}, "entry|first|chain"),
        ({"unknown": True}, "supported|unsupported|unknown"),
        ({"timing": "separate"}, "inclusive"),
        ({"first": ALL}, "eligible|CPU"),
    ],
)
def test_reject_unsafe_placements(tmp_path, spec, reason):
    with pytest.raises(ValueError, match=reason):
        extract(tmp_path, **spec)


def test_validate_real_order_and_hidden_rebinding(tmp_path):
    ex = extract(tmp_path)
    f = fc.build_spatial_candidate(ex, chosen(ex))
    rows = list(f.flex_manifest.invocations)
    wrong = [rows[0], rows[3], rows[1], rows[2], *rows[4:]]
    with pytest.raises(ValueError, match="reordered"):
        check_lowered(ex, SimpleNamespace(flex_manifest=SimpleNamespace(invocations=wrong)))

    def patched(i, mutate):
        symbols = {r.symbol: f.function_metadata[r.symbol] for r in rows}
        name = rows[i].symbol
        (fn,) = symbols[name].tir_primfuncs.values()
        symbols[name] = SimpleNamespace(tir_primfuncs={"cpu": mutate(fn)})
        return SimpleNamespace(flex_manifest=f.flex_manifest, function_metadata=symbols)

    with pytest.raises(ValueError, match="caller"):
        check_lowered(ex, patched(1, lambda f: f.with_cpu_affinity((0,))))
    with pytest.raises(ValueError, match="binding"):
        check_lowered(ex, patched(0, lambda f: f.with_cpu_affinity(ALL)))

    def parallel(fn):
        return fn.with_body(tir.For(tir.Var("i", "int32"), 0, 2, tir.ForKind.PARALLEL, fn.body))

    with pytest.raises(ValueError, match="serial"):
        check_lowered(ex, patched(4, parallel))


@pytest.mark.parametrize("call", ["call2", "call4"])
def test_verify_requantization_and_join_operands(tmp_path, call):
    ex = extract(tmp_path)
    assignments = chosen(ex)
    selected = assignments[call]
    sites = dict(ex._primitives)
    keys = {
        (link.variant, ex.source.preserved[call])
        for link in ex.links
        if link.task == selected and link.calls == (call,)
    }
    assert keys
    for key in keys:
        op = sites[key]
        changed = (
            (*op.arguments, relay.const(0, "int32")) if call == "call2" else op.arguments[::-1]
        )
        sites[key] = replace(op, arguments=changed)
    with pytest.raises(ValueError, match="stale scalar operands"):
        fc.build_spatial_candidate(replace(ex, _primitives=sites), assignments)
