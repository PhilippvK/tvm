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

"""Check source eligibility and dispatch at compiler and extraction boundaries."""

from dataclasses import replace
import json
import tarfile

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import autotvm, meta_schedule as ms, relay
from tvm.driver import flex
from tvm.flex.target import load_profile, resolve
from tvm.relay.backend import Executor, Runtime
from tvm.target import Target

HOST = "llvm -device=flex_cpu -profile=host_scalar"
MICRO = "c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp"


def model():
    x = relay.var("x", shape=(2, 8))
    w = relay.var("w", shape=(8, 8))
    mod = tvm.IRModule.from_expr(relay.Function([x, w], relay.nn.dense(x, w)))
    return flex.Model(mod, {"w": np.arange(64, dtype="float32").reshape(8, 8)})


@pytest.mark.parametrize("operation", ["build", "optimize", "extract", "compile", "list"])
@tvm.testing.requires_llvm
def test_same_binary_rechecks_profile(tmp_path, operation):
    profile = load_profile("host_scalar")
    limited = replace(profile.core.isa, scalar_dtypes=("int8", "int32"))
    path = tmp_path / "host.json"
    path.write_text(replace(profile, core=replace(profile.core, isa=limited)).to_json())
    target = f"llvm -device=flex_cpu -profile={path}"
    data = model()

    def run():
        if operation == "build":
            return relay.build(data.mod, target, params=data.params)
        if operation == "optimize":
            return relay.optimize(data.mod, target=target, params=data.params)
        if operation == "extract":
            return ms.relay_integration.extract_tasks(data.mod, target, data.params)
        if operation == "compile":
            return flex.compile(data, target=target, package_path=str(tmp_path / "host.tar"))
        return flex.tune(
            data, target=target, tasks_filter="list", tuning_records=str(tmp_path / "history")
        )

    with pytest.raises(ValueError, match="unavailable scalar data types float32"):
        run()
    path.write_text(profile.to_json())
    run()
    assert not (tmp_path / "history").exists()


@tvm.testing.requires_llvm
def test_flex_avoids_tophub(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected AutoTVM lookup on FLEX CPU")

    monkeypatch.setattr(autotvm.tophub, "context", forbidden)
    monkeypatch.setattr(autotvm.task, "get_workload", forbidden)
    data = model()
    relay.optimize(data.mod, target=HOST, params=data.params)
    relay.build(data.mod, target=HOST, params=data.params)
    (task,) = ms.relay_integration.extract_tasks(data.mod, HOST, data.params)
    assert resolve(task.target) == resolve(HOST)
    assert len(task.dispatched) == 1
    assert "flex_dense" in task.dispatched[0].script()


@tvm.testing.requires_llvm
def test_reject_incompatible_runtime():
    data = model()
    with pytest.raises(ValueError, match="runtime=cpp"):
        relay.build(data.mod, target=MICRO, params=data.params)
    with pytest.raises(ValueError, match="runtime=crt"):
        ms.relay_integration.extract_tasks(data.mod, HOST, data.params, runtime=Runtime("crt"))


@tvm.testing.requires_llvm
def test_explicit_report_and_llvm_package(tmp_path, capsys):
    data = model()
    reports = []
    check = flex.assess(data, target=HOST)
    assert check.report == flex.describe(data)
    assert check.resolution == resolve(HOST) and not check.layers[0].scalar_errors
    pkg = flex.compile(
        data, target=HOST, workload_callback=reports.append, package_path=str(tmp_path / "host.tar")
    )
    x = np.arange(16, dtype="float32").reshape(2, 8)
    result = flex.run(pkg, device="cpu", inputs={"x": x})
    np.testing.assert_array_equal(result.outputs["output_0"], x @ data.params["w"].T)
    flex.tune(
        data,
        target=HOST,
        workload_callback=reports.append,
        tasks_filter="list",
        tuning_records=str(tmp_path / "history"),
    )
    output = capsys.readouterr().out
    assert "Available MetaSchedule tasks" in output and "dense" in output
    assert reports == [check.report, check.report]
    assert not (tmp_path / "history").exists()


@tvm.testing.requires_llvm
def test_crt_aot_and_task_listing(tmp_path):
    data = model()
    options = {"runtime": Runtime("crt", {"system-lib": True}), "executor": Executor("aot")}
    (task,) = ms.relay_integration.extract_tasks(data.mod, MICRO, data.params, **options)
    assert resolve(task.target, runtime="crt") == resolve(MICRO)
    path = tmp_path / "micro.tar"
    flex.compile(data, target=MICRO, output_format="mlf", package_path=str(path), **options)
    with tarfile.open(path) as archive:
        files = {name.lstrip("./"): name for name in archive.getnames()}
        meta = json.load(archive.extractfile(files["metadata.json"]))
        assert meta["modules"]["default"]["executors"] == ["aot"]
        assert any(k.endswith("/crt/aot_executor/aot_executor.c") for k in files)
        code = b"".join(
            archive.extractfile(f).read()
            for n, f in files.items()
            if "codegen/host/src/" in n and n.endswith(".c")
        )
        assert b"dense" in code and b"__SMLAD" not in code


@tvm.testing.requires_llvm
def test_multidispatch_does_not_force_legacy_strategies(capfd):
    # There is only one matching implementation so far, even when a caller
    # asks for every valid candidate. Legacy arm_cpu and x86 names cannot apply.
    data = model()
    (task,) = ms.relay_integration.extract_tasks(data.mod, HOST, data.params, multi_dispatch=True)
    assert len(task.dispatched) == 1
    assert "flex_dense" in task.dispatched[0].script()
    assert "Skipping impl" not in capfd.readouterr().err
    assert not tvm.transform.PassContext.current().config.get("relay.backend.force_op_impl_name")


def _modules(lib):
    yield lib
    for module in lib.imported_modules:
        yield from _modules(module)


@pytest.mark.parametrize("kind", ["c", "llvm"])
@pytest.mark.parametrize(
    "spec,arch,elf_class,machine",
    [
        ("spacemit_k1 -intrinsics=ime1,rvv", "riscv64", 2, 243),
        ("cortex_m4", "thumb", 1, 40),
        ("esp32_p4 -intrinsics=pie", "riscv32", 1, 243),
        ("cv32e40p_verilator -intrinsics=corev_packed", "riscv32", 1, 243),
    ],
)
@tvm.testing.requires_llvm
def test_scalar_cross_codegen(tmp_path, kind, spec, arch, elf_class, machine):
    """Emit C source or a relocatable ELF object. Never execute target instructions."""
    if kind == "llvm" and arch not in tvm.target.codegen.llvm_get_targets():
        pytest.skip(f"LLVM was built without {arch}")
    target = Target(f"{kind} -device=flex_cpu -profile={spec}")
    state = resolve(target)
    # The M4 now has a kernel. Keep this scalar control free of requests.
    assert not state.enabled
    assert bool(state.requested) == (arch != "thumb")
    opts = {}
    if state.runtime.mode == "crt":
        opts = dict(runtime=Runtime("crt", {"system-lib": True}), executor=Executor("aot"))
    x = relay.var("x", shape=(2, 8), dtype="int8")
    w = relay.const(np.arange(32, dtype="int8").reshape(4, 8))
    mod = tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32"))
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, **opts).get_lib()
    modules = [m for m in _modules(lib) if m.type_key == kind]
    assert modules
    if kind == "c":
        code = "\n".join(m.get_source() for m in modules)
        assert "dense" in code and "__SMLAD" not in code and "ime_gemm" not in code
        return
    for i, m in enumerate(modules):
        assert f'target triple = "{state.options["mtriple"]}"' in m.get_source("ll")
        path = tmp_path / f"module{i}.o"
        m.save(str(path))
        header = path.read_bytes()[:20]
        assert header[:4] == b"\x7fELF" and header[4] == elf_class and header[5] == 1
        assert int.from_bytes(header[18:20], "little") == machine
