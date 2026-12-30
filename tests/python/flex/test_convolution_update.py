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

"""Native NK-nk updates with reduction tiles smaller than the patch."""
from dataclasses import replace
import numpy as np
import pytest
import tvm
from tvm import relay, tir
from tvm.flex.dispatch import compiler as fc, Resources
from tvm.flex.intrin import Catalog
from test_dispatch_x60 import ALL, SUB, FLAGS
from leaf_fixtures import updates, x60


def update_case(tmp_path, *, kernel=3, channels=13, cpus=SUB, mode="local"):
    family = "rvv"
    v = next(t for t in updates.catalog().entries if t.family == family)
    spare = x60.kernel(x60.Panel("rvv", 4, 16, 2), 1)
    profile = replace(updates.profile(), catalog=Catalog((v, spare)))
    path = tmp_path / "profile.json"
    path.write_text(profile.to_json())
    target = FLAGS.format(path, family).replace("-opt-level=1", "-opt-level=3 -flex-rvv-vlen=256")
    x = relay.var("data", shape=(1, 8, 8, channels), dtype="int8")
    n = 16
    w = np.arange(n * channels * kernel ** 2, dtype="int8").reshape(kernel, kernel, channels, n)
    out = relay.qnn.op.conv2d(
        x,
        relay.const(w),
        relay.const(-17),
        relay.const(0),
        relay.const(0.5),
        relay.const(0.25),
        kernel_size=(kernel, kernel),
        channels=n,
        padding=(kernel // 2,) * 4,
        data_layout="NHWC",
        kernel_layout="HWIO",
        out_dtype="int32",
    )
    return fc.extract(
        tvm.IRModule.from_expr(out),
        target,
        numerical="signed-exact",
        protocol="patch",
        toolchain="llvm22",
        resources=Resources("native", 8, 4096, {"all": ALL, "ime": SUB}, True),
        deployment=fc.CPUDeployment(
            {"rvv": ALL, "ime1": SUB}, 32, cpu_vector_bytes=dict.fromkeys(ALL, 32)
        ),
        per_call={"call0": [fc.Implementation(patch=fc.PatchPanel(v.id, mode), cpu_ids=cpus)]},
        affinity_timing="inclusive",
    )


@pytest.mark.parametrize("kernel,channels,cpus", [(3, 13, SUB), (1, 16, ALL), (1, 16, (0,))])
def test_partial_reduction_reaches_graph(tmp_path, kernel, channels, cpus):
    ex = update_case(tmp_path, kernel=kernel, channels=channels, cpus=cpus)
    (task,) = [t for t in ex.study.tasks if t.kernel]
    mapping = {"call0": task.id}
    (space,) = fc.convolution_spaces(ex, "call0")
    points = space.candidates()
    for p in points:
        assert p.access == ("view" if kernel == 1 else "local")
        assert p.private_bytes == (0 if kernel == 1 else 120)
        assert "meta_schedule.tiling_structure" in str(p.trace)
        assert "DecomposeReduction" in [i.kind.name for i in p.trace.insts]
        assert len(p.symbols) == 1
        assert "pragma_import_llvm" not in p.mod.script()
        # Verify a real K loop surrounds the intrinsic. A single whole-K call
        # would not exercise the accumulation dependency.
        sch = tir.Schedule(p.mod)
        block = sch.get_block("flex_product_o_update")
        count = 1
        for loop in sch.get_loops(block):
            count *= int(sch.get(loop).extent)
        assert count == 4 * ((kernel ** 2 * channels + 3) // 4)
    for result in (
        fc.build_spatial_candidate(ex, mapping),
        fc.build_convolution_candidate(ex, mapping, schedules={"call0": points[-1]}),
    ):
        (inv,) = result.flex_manifest.invocations
        (prim,) = result.function_metadata[inv.symbol].tir_primfuncs.values()
        assert tuple(prim.attrs["tir.cpu_affinity"]) == cpus
        assert "pragma_import_llvm" in prim.script()
        assert "llvm.riscv.vwmacc." in result.get_lib().get_source("ll")
        assert not result.flex_objects


def test_update_rejects_global_mode(tmp_path):
    with pytest.raises(ValueError, match="local"):
        update_case(tmp_path, mode="global")
