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

"""Keep ordinary CPU dispatch unchanged and prevent competing FLEX keys."""

import pytest
import tvm
from tvm import relay, te
from tvm.relay.backend.te_compiler import get_valid_implementations
from tvm.target import Target


def dense_names(target):
    x = relay.var("x", shape=(8, 8), dtype="int8")
    w = relay.var("w", shape=(8, 8), dtype="int8")
    mod = tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32"))
    body = relay.transform.InferType()(mod)["main"].body
    tensors = [te.placeholder((8, 8), dtype="int8") for _ in range(2)]
    with target:
        return [
            str(c.name)
            for c in get_valid_implementations(
                body.op, body.attrs, tensors, body.checked_type, target
            )
        ]


@pytest.mark.parametrize(
    "raw,keys",
    [
        ("llvm", ["cpu"]),
        ("c", ["cpu"]),
        ("llvm -keys=custom,cpu -device=arm_cpu", ["custom", "cpu", "arm_cpu"]),
        ("llvm -device=arm_cpu", ["arm_cpu", "cpu"]),
        ("c -mcpu=cortex-m4", ["arm_cpu", "cpu"]),
        ("llvm -mtriple=armv7l-linux-gnueabihf", ["arm_cpu", "cpu"]),
        ("llvm -device=riscv_cpu -mtriple=riscv64-unknown-linux-gnu", ["riscv_cpu", "cpu"]),
    ],
)
def test_ordinary_dispatch(raw, keys):
    target = Target(raw)
    assert list(target.keys) == keys
    assert dense_names(target) == (
        ["dense_dsp.arm_cpu"] if "cortex-m4" in raw else ["dense_nopack.x86", "dense_pack.x86"]
    )


@pytest.mark.parametrize(
    "raw",
    [
        "llvm -device=flex_cpu -profile=host_scalar",
        "c -device=flex_cpu -profile=cortex_m4 -intrinsics=packed_dotp",
        "llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=ime1,rvv",
        "c -device=flex_cpu -mcpu=cortex-m4",
        "llvm -device=flex_cpu -mtriple=armv7l-linux-gnueabihf",
        "llvm -device=flex_cpu -keys=flex_cpu,cpu",
    ],
)
def test_flex_key_priority(raw):
    target = Target(raw)
    assert target.kind.name == raw.split()[0]
    assert list(target.keys) == ["flex_cpu", "cpu"]
    assert target.kind.default_device_type == tvm.cpu(0).device_type
    assert target.attrs["device"] == "flex_cpu"
    for other in (
        Target(str(target)),
        Target(target.export()),
        tvm.ir.load_json(tvm.ir.save_json(target)),
    ):
        assert tvm.ir.structural_equal(target, other)
    if "ime1,rvv" in raw:
        assert list(target.attrs["intrinsics"]) == ["ime1", "rvv"]


@pytest.mark.parametrize(
    "raw,reason",
    [
        ("llvm -profile=host_scalar", "flex_cpu"),
        ("c -device=arm_cpu -intrinsics=packed_dotp", "flex_cpu"),
        ("llvm -keys=flex_cpu,cpu", "device"),
        ("c -device=flex_cpu -keys=arm_cpu,cpu", "keys"),
        ("llvm -device=flex_cpu -keys=cpu,flex_cpu", "keys"),
        ("llvm -device=flex_cpu -keys=flex_cpu,flex_cpu", "keys"),
        ("c -device=flex_cpu -profile=no_such_board", "profile"),
        ("c -device=flex_cpu -profile=cortex_m4 -mtriple=riscv32-unknown-elf", "mtriple"),
        ("llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=rvv,rvv", "duplicate"),
        ("llvm -device=flex_cpu -profile=host_scalar -intrinsics=ime1", "ime1"),
        ("c -device=flex_cpu -profile=cortex_m4 -intrinsics=rvv", "rvv"),
    ],
)
def test_invalid_target(raw, reason):
    with pytest.raises((ValueError, tvm.error.TVMError), match=reason):
        Target(raw)


def test_content_identity_across_paths_and_workers(tmp_path):
    import subprocess
    import sys
    from dataclasses import replace
    from tvm.flex.target import load_profile, resolve

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    from leaf_fixtures import APPS, updates

    profile = replace(updates.profile("spacemit_k1"), name="my_board")
    a.write_text(profile.to_json())
    b.write_text(a.read_text() + "\n")
    prefix = "llvm -device=flex_cpu -intrinsics=rvv -profile="
    first = Target(prefix + str(a))
    second = Target(prefix + str(b))
    assert tvm.ir.structural_equal(first, second)
    state = resolve(first)
    assert state.profile.version == 2 and state.requested == ("rvv",)
    frozen = state.profile.to_dict()
    assert [entry["id"] for entry in frozen.pop("catalog")["entries"]] == ["rvv_i8_multi4"]
    assert frozen == {k: v for k, v in profile.to_dict().items() if k != "catalog"}
    assert state.threads == 1 and state.runtime.mode == "cpp"
    assert state.unavailable["rvv"] == "target" and not state.enabled
    assert str(a) not in str(first) and str(first.attrs["profile"]) == "my_board"
    a.write_text(replace(profile, core=replace(profile.core, count=12)).to_json())
    assert resolve(prefix + str(a)).digest != state.digest
    assert resolve(first) == state
    # Workers get a self-contained snapshot even when the file is unavailable.
    filename = tmp_path / "target.txt"
    filename.write_text(str(first))
    code = """
import sys
from pathlib import Path
from tvm.flex.target import resolve
raw = Path(sys.argv[1]).read_text()
assert "flex_models" not in sys.modules
unbound = resolve(raw)
assert not unbound.enabled and "implementation" in unbound.unavailable["rvv"]
sys.path.insert(0, sys.argv[2])
from flex_models import updates
updates.catalog()
bound = resolve(raw)
assert bound.profile == unbound.profile
print(bound.digest)
assert 'tvm.flex.workload' not in sys.modules
"""
    observed = subprocess.check_output(
        [sys.executable, "-c", code, str(filename), str(APPS)], text=True
    )
    assert observed.strip() == state.digest
    exported = dict(first.export())
    exported["flex-profile-data"] = "v1_invalid"
    with pytest.raises((ValueError, tvm.error.TVMError), match="snapshot"):
        Target(exported)
    with pytest.raises((ValueError, tvm.error.TVMError), match="profile"):
        Target({**dict(first.export()), "profile": "other"})


def test_native_parser_and_explicit_runtime():
    from tvm.flex.target import resolve

    x = resolve("c -device=flex_cpu -profile=cortex_m4")
    assert x.runtime.mode == "crt" and x.options["mcpu"] == "cortex-m4"
    assert str(x.options["mtriple"]).startswith("thumbv7em")
    assert not x.requested and not x.enabled
    with pytest.raises(ValueError, match="runtime"):
        resolve("c -device=flex_cpu -profile=cortex_m4", runtime="cpp")
    with pytest.raises(ValueError, match="device"):
        resolve("llvm")
    for args in ("-num-cores=0", "-num-cores=2", "-mcpu=cortex-m7"):
        with pytest.raises((ValueError, tvm.error.TVMError), match="num-cores|mcpu"):
            Target(f"c -device=flex_cpu -profile=cortex_m4 {args}")
    with pytest.raises((ValueError, tvm.error.TVMError), match="mattr"):
        Target("llvm -device=flex_cpu -profile=spacemit_k1 -mattr=-v")
    assert resolve("llvm -device=flex_cpu -profile=spacemit_k1 -num-cores=8").threads == 8
    assert resolve("llvm -device=flex_cpu -num-cores=2").profile.name == "portable_scalar"


def test_driver_target_parsing(tmp_path):
    from tvm.driver.tvmc.target import target_from_cli
    from tvm.flex.target import load_profile, resolve

    path = tmp_path / "local.json"
    path.write_text(load_profile("spacemit_k1").to_json())
    raw = f"llvm -device=flex_cpu -profile={path} -intrinsics=ime1,rvv"
    t, extra = target_from_cli(raw)
    assert not extra and tvm.ir.structural_equal(t, Target(raw))
    both, extra = target_from_cli(raw + ", c")
    assert not extra and both.host.kind.name == "c"
    assert resolve(both).requested == ("ime1", "rvv")
    assert tvm.ir.structural_equal(target_from_cli(str(t))[0], t)
    t2, extra = target_from_cli(
        "llvm", {"llvm": {"device": "flex_cpu", "profile": str(path), "intrinsics": "ime1,rvv"}}
    )
    assert not extra and tvm.ir.structural_equal(t, t2)


def test_driver_json_and_quoted_path(tmp_path):
    import json
    from tvm.driver.tvmc.target import target_from_cli
    from tvm.flex.target import load_profile, resolve

    path = tmp_path / "custom profile.json"
    path.write_text(load_profile("spacemit_k1").to_json())
    target = target_from_cli(f"llvm -device=flex_cpu -profile='{path}' -intrinsics=ime1,rvv")[0]
    config = json.dumps(
        {"kind": "llvm", "device": "flex_cpu", "profile": str(path), "intrinsics": ["ime1", "rvv"]}
    )
    from_json = target_from_cli(config)[0]
    assert resolve(from_json) == resolve(target)
    target_file = tmp_path / "target.json"
    target_file.write_text(config)
    assert resolve(target_from_cli(str(target_file))[0]) == resolve(target)


@pytest.mark.parametrize("driver", ["flex", "tvmc"])
@pytest.mark.parametrize(
    "profile,reason", [("no_such_board", "no_such_board"), ("portable_crt", "runtime=cpp")]
)
def test_driver_rejects_incompatible_targets(tmp_path, capsys, driver, profile, reason):
    if driver == "flex":
        from tvm.driver.flex.main import main
    else:
        from tvm.driver.tvmc.main import _main as main

    path = tmp_path / "model.relay"
    x = relay.var("x", shape=(1, 3))
    path.write_text(tvm.IRModule.from_expr(x + x).astext())
    status = main(
        [
            "compile",
            "--target",
            f"llvm -device=flex_cpu -profile={profile}",
            "--input-shapes",
            "x:[1,3]",
            str(path),
            "-o",
            str(tmp_path / "unused.tar"),
        ]
    )
    assert status == 4
    error = capsys.readouterr().err
    assert reason in error and "Traceback" not in error
    assert not (tmp_path / "unused.tar").exists()


def test_exact_specialization_query_does_not_dispatch():
    # The x86 dense strategy registers for cpu. It must not satisfy an unrelated key.
    strategy = tvm.ir.Op.get("nn.dense").get_attr("FTVMStrategy")
    with Target("llvm"):
        assert strategy.has_specialization("cpu")
        assert not strategy.has_specialization("missing_device")
    op = relay.nn.log_softmax(relay.var("x", shape=(1, 4)))
    typed = relay.transform.InferType()(tvm.IRModule.from_expr(op))["main"].body
    args = (typed.op, typed.attrs, [te.placeholder((1, 4))], typed.checked_type)
    with pytest.raises(ValueError, match=r"flex_cpu.*nn.log_softmax"):
        get_valid_implementations(*args, Target("llvm -device=flex_cpu"))
    assert get_valid_implementations(*args, Target("llvm"))


def test_missing_cross_triple_cannot_fall_back_to_host(tmp_path):
    from dataclasses import replace
    from tvm.flex.target import load_profile

    arch = tvm.target.codegen.llvm_get_system_triple().split("-")[0]
    # Choose a profile that always differs from the compiler host.
    profile = load_profile("cortex_m4" if arch == "riscv64" else "spacemit_k1")
    path = tmp_path / "custom.json"
    path.write_text(replace(profile, toolchain=replace(profile.toolchain, mtriple=None)).to_json())
    prefix = f"llvm -device=flex_cpu -profile={path}"
    for option in ("", " -mtriple=default"):
        with pytest.raises((ValueError, tvm.error.TVMError), match="mtriple"):
            Target(prefix + option)
    assert (
        Target(prefix + f" -mtriple={profile.toolchain.mtriple}").attrs["mtriple"]
        == profile.toolchain.mtriple
    )


@pytest.mark.parametrize(
    "spec,field",
    [
        ("c -device=flex_cpu -profile=esp32_c3 -march=rv64imac", "march"),
        ("llvm -device=flex_cpu -profile=spacemit_k1 -mabi=ilp32", "mabi"),
        ("llvm -device=flex_cpu -profile=esp32_p4 -mabi=lp64d", "mabi"),
        ("llvm -device=flex_cpu -profile=spacemit_k1 -mattr=v", "mattr"),
    ],
)
def test_contradictory_isa_options(spec, field):
    with pytest.raises((ValueError, tvm.error.TVMError), match=field):
        Target(spec)


def test_native_profile_is_checked_on_both_kinds():
    from tvm.target import codegen

    native = codegen.llvm_get_system_triple()
    foreign = (
        "x86_64-unknown-linux-gnu" if native.startswith("riscv") else "riscv64-unknown-linux-gnu"
    )
    for kind in ("c", "llvm"):
        prefix = f"{kind} -device=flex_cpu -profile=host_scalar -mtriple="
        assert Target(prefix + native).attrs["mtriple"] == native
        with pytest.raises((ValueError, tvm.error.TVMError), match="mtriple"):
            Target(prefix + foreign)


@pytest.mark.parametrize(
    "extra",
    [
        "-profile=host_scalar -profile=portable_scalar",
        "-profile=spacemit_k1 -intrinsics=rvv -intrinsics=ime1",
        "-device=arm_cpu",
        "-keys=flex_cpu,cpu -keys=flex_cpu",
        "-profile=spacemit_k1 -intrinsics=ime1,,rvv",
        "-profile=spacemit_k1 -intrinsics=ime1,rvv,",
        "-profile=spacemit_k1 -intrinsics=,rvv",
    ],
)
def test_ambiguous_raw_target(extra):
    from tvm.driver.tvmc import TVMCException
    from tvm.driver.tvmc.target import target_from_cli

    raw = "llvm -device=flex_cpu " + extra
    with pytest.raises(TVMCException):
        target_from_cli(raw)
    with pytest.raises((ValueError, tvm.error.TVMError)):
        Target(raw)


def test_driver_rejects_conflicting_profile_options():
    from tvm.driver.tvmc import TVMCException
    from tvm.driver.tvmc.target import target_from_cli

    spec = "llvm -device=flex_cpu -profile=host_scalar"
    with pytest.raises(TVMCException, match="profile"):
        target_from_cli(spec, {"llvm": {"profile": "portable_scalar"}})
    t, _ = target_from_cli(spec, {"llvm": {"num-cores": 2}})
    assert t.attrs["num-cores"] == 2
    # Preserve pre-existing precedence for ordinary targets.
    ordinary, _ = target_from_cli("llvm -num-cores=1", {"llvm": {"num-cores": 2}})
    assert ordinary.attrs["num-cores"] == 2


def test_empty_json_requests_are_canonical():
    t = Target({"kind": "c", "device": "flex_cpu", "intrinsics": []})
    assert "intrinsics" not in t.attrs
    assert tvm.ir.structural_equal(t, Target(str(t)))
