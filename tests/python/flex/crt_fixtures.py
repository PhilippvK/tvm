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

"""Build a two-worker CRT test profile and inspect exported model code."""

import re
import tarfile

import tvm
from tvm.flex.dispatch import Resources
from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.compiler.routing import layers
from tvm.flex.intrin import pie
from tvm.relay.backend import Runtime, Executor

K16 = "pie_i8_dot16"
K48 = "pie_i8_sw32_k48"


def extract(tmp_path, mod, options, *, workers=2, **override):
    path = tmp_path / "p4.json"
    entries = [v.entry for v in pie.choices(48) if v.entry]
    path.write_text(pie.profile(entries, workers=workers).to_json())
    target = f"c -device=flex_cpu -profile={path} -intrinsics=pie -num-cores={workers}"
    res = (
        Resources("crt", 2, 128, {"all": (0, 1)}, True)
        if workers == 2
        else Resources("crt", 1, 128)
    )
    kw = dict(
        numerical="signed-int8-acc32",
        toolchain="esp-gcc",
        protocol="p4-test",
        per_call=options,
        resources=res,
        runtime=Runtime("crt", {"system-lib": True}),
        executor=Executor("aot"),
    )
    return fc.extract(mod, target, **{**kw, **override})


def rows(ex):
    return {
        call.id: [t for _, _, t in opts if not t.use_meta_schedule]
        for call, _, opts in layers(ex.assessment.report, ex.study)
    }


def code(tmp_path, factory):
    path = tmp_path / "model.tar"
    tvm.micro.export_model_library_format(factory, str(path))
    with tarfile.open(path) as a:
        return "\n".join(
            a.extractfile(p).read().decode()
            for p in a.getnames()
            if "codegen/host/src/" in p and p.endswith(".c")
        )


def widths(c):
    return list(map(int, re.findall(r"if \(TVMBackendParallelLaunch\([^\n]+, (\d+)\)", c)))
