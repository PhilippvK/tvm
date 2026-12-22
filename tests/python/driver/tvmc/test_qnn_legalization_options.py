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
"""Scoped QNN driver policy and validation of selective exclusions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

import tvm
import tvm.testing
from tvm import relay
from tvm.driver import flex, tvmc
from tvm.driver.tvmc import compiler
from tvm.driver.tvmc.pass_list import parse_pass_list_str


def test_qnn_pass_names():
    assert parse_pass_list_str(" QnnLegalize, QnnCanonicalize ") == [
        "QnnLegalize",
        "QnnCanonicalize",
    ]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_pass_list_str("QnnNoSuchPass")


def test_selective_args():
    parser = argparse.ArgumentParser()
    compiler.add_legalize_args(parser)
    args = parser.parse_args(["--disable-legalize-ops=qnn.dense, qnn.abs,qnn.dense"])
    assert args.disable_legalize_ops == ("qnn.dense", "qnn.abs")
    for value in [
        "qnn.conv2d_transpose",
        "qnn.batch_matmul",
        "qnn.typo",
        "nn.dense",
        "",
        "qnn.dense,",
    ]:
        with pytest.raises(SystemExit):
            parser.parse_args(["--disable-legalize-ops=" + value])


def model():
    data = relay.var("x", shape=(1, 4), dtype="int8")
    weight = relay.var("w", shape=(3, 4), dtype="int8")
    dense = relay.qnn.op.dense(
        data,
        weight,
        relay.const(1),
        relay.const(-2),
        relay.const(0.5),
        relay.const(0.25),
        units=3,
        out_dtype="int32",
    )
    return tvm.IRModule.from_expr(relay.Function([data, weight], dense))


def legalizes_dense():
    with tvm.target.Target("llvm -mcpu=penryn"):
        first = relay.qnn.transform.Legalize()
        canonicalize = relay.qnn.transform.CanonicalizeOps()
        partial = first(relay.transform.InferType()(model()))
        final = canonicalize(partial)
        assert "qnn.dense" not in final.astext()
        return "qnn.dense" not in partial.astext()


@tvm.testing.requires_llvm
def test_scoped_legalization():
    op = relay.op.get("qnn.dense")
    assert legalizes_dense()
    with compiler.OptionallyDisableLegalize(True):
        assert not legalizes_dense()
        assert op.get_attr("FTVMQnnLegalize") is not None
        with pytest.raises(RuntimeError, match="stop"):
            with compiler.OptionallyDisableLegalize(False, ["qnn.conv2d"]):
                assert legalizes_dense()
                raise RuntimeError("stop")
        assert not legalizes_dense()
    assert legalizes_dense()


@tvm.testing.requires_llvm
def test_concurrent_legalization():
    barrier = Barrier(2, timeout=20)

    def check(exclude):
        with compiler.OptionallyDisableLegalize(exclude):
            barrier.wait()
            try:
                return legalizes_dense()
            finally:
                barrier.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(check, (True, False))) == [False, True]


@pytest.mark.parametrize("operation", ["tune", "compile"])
def test_api_rejects_unsafe_exclusions(operation):
    with pytest.raises((ValueError, tvmc.TVMCException), match="qnn.conv2d_transpose"):
        getattr(flex, operation)(
            tvmc.TVMCModel(model(), {}),
            target="llvm",
            disable_legalize_ops=["qnn.conv2d_transpose"],
        )


@pytest.mark.parametrize("excluded", [False, True])
@tvm.testing.requires_llvm
def test_compile_preserves_canonicalization(tmp_path, excluded):
    import numpy as np

    mod = tvmc.TVMCModel(model(), {})
    package = flex.compile(
        mod,
        target="llvm",
        disable_legalize_ops="qnn.dense" if excluded else None,
        package_path=str(tmp_path / "model.tar"),
    )
    x = np.arange(4, dtype="int8").reshape(1, 4)
    w = np.arange(12, dtype="int8").reshape(3, 4)
    output = flex.run(package, device="cpu", inputs={"x": x, "w": w}).outputs["output_0"]
    np.testing.assert_array_equal(output, (x.astype("int32") - 1) @ (w.astype("int32") + 2).T)


@pytest.mark.parametrize("command", ["compile", "tune"])
def test_driver_policy_on_exception(tmp_path, monkeypatch, command):
    from tvm.driver.flex.main import main
    from tvm.driver.tvmc import autotuner

    path = tmp_path / "model.tflite"
    path.touch()
    monkeypatch.setattr(compiler.frontends, "load_model", lambda *args, **kwargs: object())

    def stop_after_options(*args, **kwargs):
        config = tvm.transform.PassContext.current().config
        assert list(config["relay.qnn.disable_legalize_ops"]) == ["qnn.dense"]
        raise tvmc.TVMCException("intentional failure")

    driver = compiler if command == "compile" else autotuner
    monkeypatch.setattr(driver, command + "_model", stop_after_options)
    with tvm.transform.PassContext(config={"tir.disable_vectorize": True}):
        args = [command, "-o", "output", "--disable-legalize-ops", "qnn.dense", str(path)]
        assert main(args) == 4
        config = tvm.transform.PassContext.current().config
        assert "relay.qnn.disable_legalize_ops" not in config
        assert config["tir.disable_vectorize"]
        assert main([*args, "--disable-legalize-ops", "nn.dense"]) == 2


def test_reject_canonicalization_conflict():
    with pytest.raises(tvmc.TVMCException, match="requires QnnCanonicalize"):
        flex.compile(
            tvmc.TVMCModel(model(), {}),
            target="llvm",
            disable_legalize=True,
            disabled_pass=["QnnCanonicalize"],
        )
