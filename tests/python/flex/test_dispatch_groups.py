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

"""The fixed group path requires capabilities, an ordered topology and native code."""

from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc, Resources
from leaf_fixtures import ime1, with_updates
from tvm.flex.target import resolve
from tvm.flex.intrin.artifact import artifact

ALL = tuple(range(8))
SUB = tuple(range(4))
CPU = Resources("native", 8, 0, {"all": ALL, "ime": SUB}, True)
TARGET = (
    "llvm -device=flex_cpu -profile=muse_pi_pro -intrinsics=ime1,rvv "
    "-mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v -num-cores=8 -opt-level=1"
)
IME = "ime1_i8_4x4x8"
VEC = "rvv_i8_multi4"


def graph(rows=(1, 8, 3), n=64, k=128, dynamic=False):
    params = []
    outputs = []
    for i, m in enumerate(rows):
        x = relay.var(f"x{i}", shape=(m, k), dtype="int8")
        params.append(x)
        if dynamic:
            w = relay.var(f"w{i}", shape=(n, k), dtype="int8")
            params.append(w)
        else:
            w = relay.const((i + np.arange(k * n)).astype("int8").reshape(n, k))
        outputs.append(relay.nn.dense(x, w, out_dtype="int32"))
    return tvm.IRModule.from_expr(relay.Function(params, relay.Tuple(outputs)))


def extract(deployment, mod=None, target=TARGET, resources=CPU, **kwargs):
    return fc.extract(
        graph() if mod is None else mod,
        with_updates(target),
        protocol="cases",
        toolchain="rv64",
        numerical="exact",
        resources=resources,
        deployment=deployment,
        **kwargs,
    )


@pytest.fixture
def device(monkeypatch):
    # Unit tests never execute native code. Exercise the released object and
    # its actual digest separately in the on-board integration suite.
    import hashlib

    mock = b"test-only"
    monkeypatch.setattr(ime1, "OBJECT_SHA256", hashlib.sha256(mock).hexdigest())
    return fc.CPUDeployment({"rvv": ALL, "ime1": SUB}, 32, {"ime1": mock})


def test_group_preconditions(device):
    with pytest.raises(ValueError, match="serial target"):
        extract(None)
    with pytest.raises(ValueError, match="pinning"):
        extract(device, resources=replace(CPU, pinning=False))
    with pytest.raises(ValueError, match="worker"):
        extract(device, resources=replace(CPU, workers=4))
    with pytest.raises(ValueError, match="topology"):
        extract(device, resources=replace(CPU, topology={"all": ALL}))
    with pytest.raises(ValueError, match="capabil"):
        extract(device, resources=replace(CPU, topology={"all": ALL, "ime": ALL[4:]}))
    with pytest.raises(ValueError, match="capabil"):
        extract(replace(device, features={"ime1": SUB, "rvv": ALL[:7]}))
    with pytest.raises(ValueError, match="32 bytes"):
        extract(replace(device, vector_bytes=16))
    for objects in ({}, {"ime1": b"wrong"}):
        with pytest.raises(ValueError, match="object"):
            extract(replace(device, objects=objects))
    with pytest.raises(ValueError, match="target"):
        extract(device, target=TARGET.replace(",+v ", " "))
    assert not resolve(with_updates(TARGET)).enabled


def test_fixed_plans_and_object_identity(device):
    ex = extract(device)
    assert [l.selected for l in ex.assessment.layers] == [VEC, IME, VEC]
    assert [c.kernel_id for c in ex.assessment.layers[1].candidates if not c.reasons] == [IME, VEC]
    assert not ex.search_tasks
    tasks = {t.id: t for t in ex.study.tasks}
    chosen = [tasks[v.steps[0].task] for v in ex.study.variants if v.control == "default"]
    assert [t.execution.cpu_ids for t in chosen] == [ALL, SUB, ALL]
    assert all(t.execution.threads == len(t.execution.cpu_ids) for t in chosen)
    assert ex.assessment.resolution.object_digests["ime1"] == ime1.OBJECT_SHA256
    assert b"test-only" not in ex.study.to_json().encode()
    assert not resolve(with_updates(TARGET)).enabled


def test_shapes_weights_and_priority(device):
    def selected(**kwargs):
        return extract(device, graph((8,), **kwargs)).assessment.layers[0]

    assert selected(k=124).selected == VEC
    assert selected(n=63).selected is None
    assert selected(k=127).selected is None
    assert selected(dynamic=True).selected is None
    assert {r.code for c in selected(dynamic=True).candidates for r in c.reasons} == {"packing"}
    rev = extract(device, target=TARGET.replace("ime1,rvv", "rvv,ime1"))
    assert [l.selected for l in rev.assessment.layers] == [VEC] * 3


def test_import_matches_external_matrix_leaf(device):
    ex = extract(device)
    result = artifact(ex.assessment.resolution, IME)
    assert "call void @" + ime1.SYMBOL in result.payload
    assert ime1.OBJECT_SHA256 in result.source
    assert result.pragma == "import_llvm"


def test_fixed_parallel_import_and_placement(device):
    ex = extract(device)
    factory = fc.build_default(ex)
    manifest = factory.flex_manifest
    tasks = {t.id: t for t in ex.study.tasks}
    assert [tasks[item.task].execution.cpu_ids for item in manifest.invocations] == [ALL, SUB, ALL]
    for item in manifest.invocations:
        task = tasks[item.task]
        fn = next(iter(factory.function_metadata[item.symbol].tir_primfuncs.values()))
        assert tuple(map(int, fn.attrs["tir.cpu_affinity"])) == task.execution.cpu_ids
        assert "T.parallel" in fn.script()
        kernel = artifact(ex.assessment.resolution, task.kernel.id)
        assert kernel.symbol in fn.script()
        assert "pragma_import_llvm" in fn.script()
    llvm = factory.get_lib().get_source("ll")
    assert "runtime.BindCPUGroup" in llvm and "CPU execution policy affinity violation" in llvm
    assert "call void @" + ime1.SYMBOL in llvm
    assert factory.flex_objects == device.objects
    again = fc.build_default(extract(device), replay=fc.Manifest.from_json(manifest.to_json()))
    assert again.flex_manifest == manifest


def test_reject_stale_groups_and_artifacts(device):
    ex = extract(device)
    saved = fc.build_default(ex).flex_manifest
    another = extract(
        device, resources=replace(CPU, topology={"all": tuple(reversed(ALL)), "ime": SUB})
    )
    with pytest.raises(ValueError, match="stale"):
        fc.build_default(another, replay=saved)
    with pytest.raises(ValueError, match="object"):
        fc.build_default(replace(ex, deployment=replace(device, objects={})), replay=saved)
    tasks = ex.study.tasks
    idx = next(i for i, t in enumerate(tasks) if t.kernel.id == IME)
    original = tasks[idx]
    for fake in (
        replace(original, execution=replace(original.execution, cpu_ids=ALL[4:])),
        replace(original, packing="stale"),
    ):
        bad = replace(ex.study, tasks=tasks[:idx] + (fake,) + tasks[idx + 1 :])
        with pytest.raises(ValueError, match="stale"):
            fc.build_default(replace(ex, study=bad), replay=saved)


def test_reject_modified_packed_bytes_and_missing_deployment(device):
    ex = extract(device)
    where = ("call1.default", "call1")
    orig = ex._primitives[where]
    actual = orig.arguments[1].data.numpy()
    actual.flat[-1] ^= 1
    fake = replace(orig, arguments=(0, relay.const(actual)))
    with pytest.raises(ValueError, match="stale packed"):
        fc.build_default(replace(ex, _primitives={**ex._primitives, where: fake}))
    with pytest.raises(ValueError, match="deployment"):
        fc.build_default(replace(ex, deployment=None))
    with pytest.raises(ValueError, match="fixed assignments"):
        fc.build_trivial(ex)


@pytest.mark.parametrize("kwargs", [{"dynamic": True}, {"k": 127}, {"n": 63}])
def test_grouped_scalar_fallback(device, kwargs):
    ex = extract(device, graph((8,), **kwargs))
    factory = fc.build_default(ex)
    (item,) = factory.flex_manifest.invocations
    assert item.task.startswith("scalar.fixed.")
    func = next(iter(factory.function_metadata[item.symbol].tir_primfuncs.values()))
    assert tuple(map(int, func.attrs["tir.cpu_affinity"])) == (0,)
    llvm = factory.get_lib().get_source("ll")
    assert ime1.SYMBOL not in llvm and "flex_uk_" not in llvm
    assert "runtime.BindCPUGroup" in llvm


@pytest.mark.parametrize("fail", [False, True])
def test_run_grouped_always_resets_on_the_caller(monkeypatch, fail):
    import threading

    calls = []
    caller = threading.get_ident()

    class Executor:
        def run(self, **kwargs):
            calls.append((threading.get_ident(), kwargs))
            if fail:
                raise RuntimeError("controlled failure")
            return "ok"

    monkeypatch.setattr(
        tvm.runtime, "reset_cpu_affinity", lambda: calls.append((threading.get_ident(), "reset"))
    )
    if fail:
        with pytest.raises(RuntimeError, match="controlled failure"):
            fc.run_grouped(Executor(), x=1)
    else:
        assert fc.run_grouped(Executor(), x=1) == "ok"
    assert calls == [(caller, {"x": 1}), (caller, "reset")]


def test_fixed_cpu_ids_distinguish_repeated_workloads(device):
    # A non-prefix ordered subset must survive sharing, code generation and replay.
    ids = {"call1": [0, 2, 4, 6]}
    xs = [relay.var(f"x{i}", shape=(1, 128), dtype="int8") for i in range(3)]
    weight = relay.const(np.arange(8192, dtype="int8").reshape(64, 128))
    ys = [relay.nn.dense(x, weight, out_dtype="int32") for x in xs]
    mod = tvm.IRModule.from_expr(relay.Function(xs, relay.Tuple(ys)))
    assert len(extract(device, mod).study.tasks) == 1
    ex = extract(device, mod, call_cpu_ids=ids)
    ids["call1"][0] = 7
    assert ex.call_cpu_ids == {"call1": (0, 2, 4, 6)}
    with pytest.raises(TypeError):
        ex.call_cpu_ids["call0"] = SUB
    tasks = {t.id: t for t in ex.study.tasks}
    out = fc.build_default(ex)
    saved = out.flex_manifest
    uses = {item.call: item for item in saved.invocations}
    assert len(tasks) == 2
    assert uses["call0"].task == uses["call2"].task != uses["call1"].task
    assert uses["call0"].symbol == uses["call2"].symbol != uses["call1"].symbol
    for name, item in uses.items():
        cpus = ex.call_cpu_ids.get(name, ALL)
        plan = tasks[item.task].execution
        assert (plan.threads, plan.cpu_ids) == (len(cpus), cpus)
        fn = next(iter(out.function_metadata[item.symbol].tir_primfuncs.values()))
        assert tuple(map(int, fn.attrs["tir.cpu_affinity"])) == cpus
    fresh = extract(device, mod, call_cpu_ids={"call1": (0, 2, 4, 6)})
    assert (
        fc.build_default(fresh, replay=fc.Manifest.from_json(saved.to_json())).flex_manifest
        == saved
    )
    for other in ({"call1": SUB}, {"call0": (0, 2, 4, 6)}, {}):
        with pytest.raises(ValueError):
            fc.build_default(extract(device, mod, call_cpu_ids=other), replay=saved)
        with pytest.raises(ValueError, match="stale"):
            fc.build_default(replace(ex, call_cpu_ids=other))


def test_fixed_cpu_ids_use_original_call_names(device):
    x = relay.var("x", shape=(1, 128), dtype="int8")
    w = relay.reshape(relay.const(np.arange(8192, dtype="int8")), (64, 128))
    mod = tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32"))
    with pytest.raises(ValueError, match="preserved"):
        extract(device, mod, call_cpu_ids={"call0": SUB})
    ex = extract(device, mod, call_cpu_ids={"call1": SUB})
    assert ex.source.preserved == {"call1": "call0"}
    assert ex.study.tasks[0].execution.cpu_ids == SUB
    assert fc.build_default(ex).flex_manifest.invocations[0].call == "call1"
    with pytest.raises(ValueError, match="preserved"):
        fc.build_default(replace(ex, call_cpu_ids={"call1": SUB, "call0": SUB}))


@pytest.mark.parametrize(
    "bad",
    [
        (),
        {"call9": SUB},
        {0: SUB},
        {"call0": None},
        {"call0": []},
        {"call1": {0, 1}},
        {"call0": (True,)},
        {"call1": (0.0,)},
        {"call0": (0, 0)},
        {"call0": (2, 1)},
        {"call0": (-1,)},
        {"call0": (8,)},
        {"call1": (0, 1, 2, 4)},
        {"call1": ALL},
    ],
)
def test_fixed_cpu_ids_reject_invalid_placements(device, bad):
    with pytest.raises(ValueError):
        extract(device, call_cpu_ids=bad)


def test_fixed_cpu_ids_require_verified_deployment_and_budget(device):
    with pytest.raises(ValueError, match="deployment"):
        extract(None, target=TARGET.replace("cores=8", "cores=1"), call_cpu_ids={"call0": (0,)})
    with pytest.raises(ValueError, match="threads"):
        extract(device, target=TARGET.replace("cores=8", "cores=4"), call_cpu_ids={"call0": ALL})
    with pytest.raises(ValueError, match="scalar"):
        extract(device, graph((1,), n=3), call_cpu_ids={"call0": SUB})
    ex = extract(device, graph((1,), n=3), call_cpu_ids={"call0": (6,)})
    assert ex.study.tasks[0].execution.cpu_ids == (6,)
    reversed_cpu = replace(CPU, topology={"all": tuple(reversed(ALL)), "ime": SUB})
    with pytest.raises(ValueError, match="order"):
        extract(device, resources=reversed_cpu, call_cpu_ids={"call0": SUB})
    ex = extract(device, resources=reversed_cpu, call_cpu_ids={"call0": (7, 4, 2), "call1": (0, 2)})
    assert {t.execution.cpu_ids for t in ex.study.tasks} == {(7, 4, 2), (0, 2), ALL[::-1]}


def test_grouped_full_range_clip_preserves_copy(device):
    x = relay.var("x", shape=(1, 16), dtype="int8")
    ex = extract(device, tvm.IRModule.from_expr(relay.clip(x, -128, 127)))
    out = fc.build_default(ex)
    saved = out.flex_manifest
    f = next(iter(out.function_metadata[saved.invocations[0].symbol].tir_primfuncs.values()))
    assert len(f.buffer_map) == 2 and tuple(map(int, f.attrs["tir.cpu_affinity"])) == (0,)
    assert fc.build_default(ex, replay=saved).flex_manifest == saved
