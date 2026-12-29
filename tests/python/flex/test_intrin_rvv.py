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

"""Lazy RV64 Linux vector provider and exact per-occurrence packing decisions."""

from dataclasses import replace
import shutil

import numpy as np
import pytest
import tvm
from tvm import relay
from leaf_fixtures import updates, with_updates
from tvm.flex.intrin.artifact import artifact, canonicalize
from tvm.flex.intrin.match import implementation_checks, target_checks
from tvm.flex.target import assess, resolve
from tvm.flex.workload import describe

BASE = "llvm -device=flex_cpu -profile=muse_pi_pro -num-cores=1"
RVV = BASE + " -intrinsics=rvv -mabi=lp64d -mattr=+m,+a,+f,+d,+c,+v"
KERNEL = "rvv_i8_multi4"


def _graph(n=64, k=128):
    x = relay.var("x", shape=(1, k), dtype="int8")
    w = relay.var("w", shape=(n, k), dtype="int8")
    c = relay.const(np.arange(n * k).astype("int8").reshape(n, k))
    calls = [relay.nn.dense(x, wt, out_dtype="int32") for wt in (c, w)]
    return tvm.IRModule.from_expr(relay.Function([x, w], relay.Tuple(calls)))


def test_select_only_the_packable_occurrence():
    report = describe(_graph())
    a = assess(with_updates(RVV), report)
    assert a.resolution.enabled == ("rvv",)
    fixed, dynamic = a.layers
    assert fixed.selected == KERNEL and fixed.candidates[0].packed_bytes == 64 * 128
    assert dynamic.selected is None
    assert [r.code for r in dynamic.candidates[0].reasons] == ["packing"]
    assert not any(layer.selected for layer in assess(BASE, report).layers)
    assert not assess(with_updates(RVV), describe(_graph(63))).layers[0].selected
    assert not assess(with_updates(RVV), describe(_graph(k=127))).layers[0].selected


@pytest.mark.parametrize(
    "target, reason",
    [
        (RVV.replace(",+v", ""), "target"),
        (RVV.replace(" -mabi=lp64d", ""), "target"),
        (RVV.replace("cores=1", "cores=8"), "affinity"),
        (BASE + " -intrinsics=rvv", "target"),
    ],
)
def test_fail_closed_before_compilation(target, reason):
    state = resolve(with_updates(target))
    assert not state.enabled and reason in state.unavailable["rvv"]
    with pytest.raises(ValueError, match=reason):
        artifact(state, KERNEL)


def test_do_not_extend_provider_beyond_its_contract():
    entry = updates.catalog().get(KERNEL)
    insn = entry.instruction
    wrong = replace(entry, instruction=replace(insn, op=replace(insn.op, k=8)))
    assert "implementation" in {r.code for r in implementation_checks(wrong)}
    req = replace(entry.requirements, extensions=())
    assert "implementation" in {
        r.code for r in implementation_checks(replace(entry, requirements=req))
    }
    state = resolve(with_updates(RVV.replace("=rvv ", "=rvv,ime1 ")))
    assert "affinity" in {r.code for r in target_checks(replace(entry, family="ime1"), state)}
    assert state.enabled == ("rvv",) and "ime1" in state.unavailable


def test_vector_update_import():
    if not tvm.runtime.enabled("llvm") or not shutil.which(
        f"clang-{tvm.target.codegen.llvm_version_major()}"
    ):
        pytest.skip("requires matching Clang")
    state = resolve(with_updates(RVV))
    entry = state.profile.catalog.get(KERNEL)
    generated = artifact(state, KERNEL)
    assert generated.pragma == "import_llvm"
    assert "#include <riscv_vector.h>" in generated.source
    assert "@llvm.riscv.vwmacc." in generated.payload
    with pytest.raises(ValueError, match="vwmacc"):
        canonicalize(
            generated.payload.replace("vwmacc", "other"), generated.symbol, generated.context, entry
        )


def _extract(resources=None):
    from tvm.flex.dispatch import compiler

    kwargs = {} if resources is None else {"resources": resources}
    return compiler.extract(
        _graph(),
        with_updates(RVV),
        numerical="int32-exact",
        protocol="no-timing",
        toolchain="rv64",
        **kwargs,
    )


def test_heterogeneous_extraction_requires_verified_serial_placement():
    from tvm.flex.dispatch import Resources, Study

    ids = {"all": tuple(range(8)), "ime": (0, 1, 2, 3)}
    resources = Resources("pinned-pool", 1, 0, ids, True)
    with pytest.raises(ValueError, match="verified physical topology"):
        _extract()
    with pytest.raises(ValueError, match="pinning"):
        _extract(replace(resources, pinning=False))
    with pytest.raises(ValueError, match="duplicate entry in cpu_ids"):
        _extract(replace(resources, topology={"all": (0, 0, 2, 3, 4, 5, 6, 7)}))
    ex = _extract(resources)
    assert ex.study.snapshot.resources == resources
    assert Study.from_json(ex.study.to_json()) == ex.study
    assert all(t.execution.cpu_ids == (0,) and t.execution.threads == 1 for t in ex.study.tasks)
    assert {t.execution.family for t in ex.study.tasks} == {None, "rvv"}
    assert {v.id for v in ex.study.variants if v.id.endswith(KERNEL)} == {"call0." + KERNEL}
    other = _extract(replace(resources, topology={**ids, "all": tuple(reversed(ids["all"]))}))
    assert all(t.execution.cpu_ids == (7,) for t in other.study.tasks)
    assert not {t.id for t in ex.study.tasks} & {t.id for t in other.study.tasks}
