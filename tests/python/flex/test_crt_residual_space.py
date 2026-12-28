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

"""Model-selected quantized add on a target with no ISA extensions."""

from dataclasses import replace
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc, Resources
from tvm.flex.intrin import Catalog, ResidualKernel, Requirements
from tvm.flex.target import Family, Runtime, load_profile, resolve
from tvm.flex.target.catalog import CatalogProfile
from test_crt_residual import model, offers, mapping

FAMILY = "quantized_add"
KERNEL = ResidualKernel("portable_five", FAMILY, "test_s8", 5)


def profile(entries):
    base = load_profile("portable_scalar")
    return CatalogProfile(
        **{
            **base.to_dict(),
            "version": 2,
            "core": replace(base.core, count=2, cpu_ids=(0, 1)),
            "runtimes": (Runtime("crt", "external", True),),
            "families": (Family(FAMILY, ()),),
            "catalog": Catalog(residuals=tuple(entries)),
        }
    )


def target(tmp_path, entries, *, active=True):
    path = tmp_path / "device.json"
    path.write_text(profile(entries).to_json())
    return f"c -device=flex_cpu -profile={path} -num-cores=2" + (
        f" -intrinsics={FAMILY}" if active else ""
    )


def graph(tmp_path, entries=(KERNEL,), launch=0, **kw):
    mod = model(**kw)
    ex = fc.extract(
        mod,
        target(tmp_path, entries),
        numerical="signed-int8-acc32",
        toolchain="generic-c",
        protocol="residual-test",
        per_call=offers(mod),
        resources=Resources("crt", 2, 128, {"all": (0, 1)}, True),
        runtime=relay.backend.Runtime("crt", {"system-lib": True}),
        executor=relay.backend.Executor("aot"),
    )
    return ex, mapping(ex, launch)


def test_manifest_and_target_snapshot(tmp_path):
    old = Catalog()
    assert old.to_json() == '{"entries":[],"version":1}'
    combined = old.merge(Catalog(residuals=(KERNEL,)))
    assert Catalog.from_json(combined.to_json()) == combined
    assert old.merge(old) == old
    for bad in [
        dict(lanes=0),
        dict(lanes=True),
        dict(provider="bad/path"),
        dict(dtype="int32"),
        dict(operation="mul"),
        dict(abi="unknown"),
        dict(rounding="single"),
    ]:
        with pytest.raises(ValueError):
            replace(KERNEL, **bad)
    with pytest.raises(ValueError):
        combined.merge(Catalog(residuals=(replace(KERNEL, lanes=3),)))
    active = resolve(target(tmp_path, [KERNEL]))
    assert active.enabled == (FAMILY,) and active.profile.catalog.residuals == (KERNEL,)
    inactive = resolve(target(tmp_path, [KERNEL], active=False))
    assert not inactive.enabled and not inactive.profile.catalog.residuals
    for req in (
        Requirements(alignment=2),
        Requirements(workspace=1),
        Requirements(kinds=("llvm",)),
        Requirements(extensions=("missing",)),
    ):
        assert not resolve(target(tmp_path, [replace(KERNEL, requirements=req)])).enabled


def test_portable_task_has_no_embedded_provider(tmp_path):
    ex, chosen = graph(tmp_path)
    assert "call0" in chosen and ex.assessment.resolution.enabled == (FAMILY,)
    f = fc.build_crt_candidate(ex, chosen)
    assert f.flex_manifest.invocations[0].candidate == chosen["call0"]
