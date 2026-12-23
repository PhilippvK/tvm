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

"""CLI intrinsic queries are metadata-only, including model rejection details."""

import json
import subprocess
import sys
import numpy as np
import tvm
from tvm import relay
from tvm.driver.flex.main import main
from tvm.flex.intrin import builtin_catalog, load_catalog

SPEC = "llvm -device=flex_cpu -profile=host_scalar -intrinsics=portable_multi_dotp,portable_dotp"


def test_query_without_generators():
    probe = """
import sys
from tvm.driver.flex.main import main
assert main(sys.argv[1:])==0
for mod in ("tvm.flex.intrin.artifact","tvm.flex.intrin.tensorize","tvm.tir.tensor_intrin",
            "tvm.flex.workload","tvm.driver.tvmc"):
    assert mod not in sys.modules,mod
"""
    data = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", probe, "intrin", "query", "--target", SPEC, "--json"], text=True
        )
    )
    assert data["version"] == 1
    assert data["enabled"] == ["portable_multi_dotp", "portable_dotp"]
    assert {e["id"] for e in data["entries"]} == {"i8_dot4", "i8_multi4", "f32_dot4"}
    assert data["layers"] == []


def test_describe_layer(tmp_path, capsys):
    x = relay.var("x", shape=(1, 8), dtype="int8")
    w = relay.const(np.arange(32, dtype="int8").reshape(4, 8))
    dense = relay.nn.dense(x, w, out_dtype="int32")
    path = tmp_path / "model.relay"
    path.write_text(tvm.IRModule.from_expr(relay.nn.relu(dense)).astext(show_meta_data=True))
    args = ["intrin", "query", "--target", SPEC, "--model", str(path)]
    assert main(args + ["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    first, second = data["layers"]
    assert first["selected"] == "i8_multi4"
    assert first["candidates"][0]["packed_bytes"] == 32
    assert second["selected"] is None
    assert "operation" in {r["code"] for r in second["candidates"][0]["reasons"]}
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "i8_multi4" in text and "scalar" in text and "operation" in text


def test_load_idempotent_and_safe(tmp_path, capsys):
    source = tmp_path / "input.json"
    dest = tmp_path / "validated.json"
    source.write_text(json.dumps(builtin_catalog().to_dict(), indent=4))
    args = ["intrin", "load", "--catalog", str(source), "--output", str(dest)]
    assert main(args) == main(args) == 0
    assert load_catalog(dest) == builtin_catalog()
    assert dest.read_text() == builtin_catalog().to_json() + "\n"
    dest.write_text("manual edit")
    assert main(args) == 4 and dest.read_text() == "manual edit"
    source.write_text('{"unknown":2}')
    assert main(args) == 4
    assert "Traceback" not in capsys.readouterr().err


def test_errors_and_missing_entry(capsys):
    args = ["intrin", "query", "--target"]
    assert main(args + ["llvm"]) == 4
    assert main(args + [SPEC, "--runtime", "crt"]) == 4
    assert main(args + ["c -device=flex_cpu -profile=bad_profile"]) == 4
    err = capsys.readouterr().err
    assert "Traceback" not in err and "bad_profile" in err
    assert main(args + ["llvm -device=flex_cpu -profile=spacemit_k1 -intrinsics=ime1"]) == 0
    text = capsys.readouterr().out
    assert "ime1" in text and "no registered kernel" in text


def test_missing_clang_diagnostic(tmp_path, monkeypatch, capsys):
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = relay.const(np.arange(32, dtype="int8").reshape(4, 8))
    mod = tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32"))
    path = tmp_path / "test.relay"
    path.write_text(mod.astext(show_meta_data=True))
    output = tmp_path / "lib.tar"
    monkeypatch.setenv("PATH", "")
    status = main(
        ["compile", "--target", SPEC, "--input-shapes", "x:[3,8]", "-o", str(output), str(path)]
    )
    error = capsys.readouterr().err
    assert status == 4 and not output.exists()
    assert "missing compiler clang-" in error and "Traceback" not in error
