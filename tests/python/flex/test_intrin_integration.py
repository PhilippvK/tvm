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

"""An ordinary frontend graph, MetaSchedule task listing and AOT/CRT packaging."""

import json
import subprocess
import tarfile
from unittest.mock import Mock

import numpy as np
import pytest
import tvm
from tvm import relay, meta_schedule as ms
from tvm.driver import flex
from tvm.flex.intrin.artifact import artifact
from tvm.flex.target import resolve
from tvm.relay.backend import Executor, Runtime

M4 = "c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp"
HOST = "llvm -device=flex_cpu -profile=host_scalar -intrinsics=portable_multi_dotp"


def model():
    data = relay.var("x", shape=(3, 8), dtype="int8")
    weight = relay.var("w", shape=(8, 8), dtype="int8")
    expr = relay.nn.dense(data, weight, out_dtype="int32") + relay.const(
        np.arange(8, dtype="int32")
    )
    mod = tvm.IRModule.from_expr(relay.Function([data, weight], expr))
    return flex.Model(mod, {"w": np.arange(64, dtype="int8").reshape(8, 8) - 32})


def options():
    return {"runtime": Runtime("crt", {"system-lib": True}), "executor": Executor("aot")}


@pytest.mark.parametrize("spec,entry", [(M4, "arm_dot2"), (HOST, "i8_multi4")])
def test_extraction_and_list(spec, entry, tmp_path, monkeypatch, capsys):
    from tvm.contrib.micro.meta_schedule import local_builder_micro, project_runner
    from tvm.driver.tvmc import autotuner

    data = model()
    assert flex.assess(data, target=spec).layers[0].selected == entry
    micro = spec == M4
    optimized, _ = relay.optimize(data.mod, target=spec, params=data.params)
    assert "nn.flex_packed_dense" in optimized.astext()
    blocked = Mock(side_effect=AssertionError("listing must not materialize or measure a kernel"))
    monkeypatch.setattr(local_builder_micro, "get_local_builder_micro", blocked)
    monkeypatch.setattr(project_runner, "ProjectRunner", blocked)
    monkeypatch.setattr(autotuner, "schedule_tasks_ms", blocked)
    monkeypatch.setattr("tvm.flex.intrin.tensorize.register", blocked)
    (task,) = ms.relay_integration.extract_tasks(
        data.mod, spec, data.params, multi_dispatch=True, **(options() if micro else {})
    )
    assert len(task.dispatched) == 1 and "flex_packed_dense" in task.task_name
    text = task.dispatched[0].script()
    assert "flex.kernel_id" in text and entry in text and "pragma_import" not in text
    assert resolve(task.target) == resolve(spec)
    flex.tune(
        data,
        target=spec,
        tasks_filter="list",
        include_simple_tasks=True,
        tuning_records=str(tmp_path / "history"),
        **({"micro_template_dir": str(tmp_path)} if micro else {}),
    )
    output = capsys.readouterr().out
    assert "Available MetaSchedule tasks" in output and "flex_packed_dense" in output
    assert not (tmp_path / "history").exists()
    blocked.assert_not_called()


def test_flex_host_package(tmp_path):
    data = model()
    package = flex.compile(data, target=HOST, package_path=str(tmp_path / "lib.tar"))
    x = np.arange(24, dtype="int8").reshape(3, 8)
    result = flex.run(package, device="cpu", inputs={"x": x})
    np.testing.assert_array_equal(
        result.outputs["output_0"], x.astype("int32") @ data.params["w"].T + np.arange(8)
    )


def test_aot_crt_packed_mlf(tmp_path):
    data = model()
    path = tmp_path / "micro.tar"
    flex.compile(data, target=M4, output_format="mlf", package_path=str(path), **options())
    with tarfile.open(path) as archive:
        files = {name.lstrip("./"): name for name in archive.getnames()}
        meta = json.load(archive.extractfile(files["metadata.json"]))
        assert meta["modules"]["default"]["executors"] == ["aot"]
        assert any(k.endswith("/crt/aot_executor/aot_executor.c") for k in files)
        code = "\n".join(
            archive.extractfile(f).read().decode()
            for n, f in files.items()
            if "codegen/host/src/" in n and n.endswith(".c")
        )
    imported = artifact(resolve(M4), "arm_dot2")
    assert imported.source.strip() in code
    assert code.count(imported.symbol + "(") >= 2 and "flex_packed_dense" in code
    # Compile the exact C import with a freestanding driver, without a board sysroot.
    source = (
        imported.source
        + f"""
int32_t run(int8_t* a, int8_t* b, int32_t acc) {{
    return {imported.symbol}(a, b, acc);
}}
"""
    )
    cmd = [
        "clang-18",
        "--target=thumbv7em-none-eabi",
        "-mcpu=cortex-m4",
        "-ffreestanding",
        "-O3",
        "-S",
        "-x",
        "c",
        "-",
        "-o",
        "-",
    ]
    asm = subprocess.check_output(cmd, input=source, text=True)
    assert "smlad" in asm.lower()


@pytest.mark.parametrize("profile", ["cortex_m4", "cortex_m7"])
def test_arm_llvm_aot(tmp_path, profile):
    data = model()
    target = M4.replace("c -", "llvm -").replace("cortex_m4", profile)
    lib = relay.build(data.mod, target=target, params=data.params, **options()).get_lib()

    def modules(m):
        yield m
        for child in m.imported_modules:
            yield from modules(child)

    code = []
    for i, module in enumerate(modules(lib)):
        if module.type_key == "llvm":
            path = tmp_path / f"m{i}.o"
            module.save(str(path))
            code.append(subprocess.check_output(["llvm-objdump-18", "-d", str(path)], text=True))
    assert any("smlad" in asm.lower() for asm in code)
