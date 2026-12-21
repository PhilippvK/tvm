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

import argparse
import pytest
from tvm.driver.tvmc.pass_list import parse_pass_list_str


def test_parse_pass_list_str():
    assert [""] == parse_pass_list_str("")
    assert ["FoldScaleAxis", "FuseOps"] == parse_pass_list_str("FoldScaleAxis,FuseOps")

    with pytest.raises(argparse.ArgumentTypeError) as ate:
        parse_pass_list_str("MyYobaPass,MySuperYobaPass,FuseOps")

    assert "MyYobaPass" in str(ate.value)
    assert "MySuperYobaPass" in str(ate.value)
    assert "FuseOps" in str(ate.value)


def test_qnn_pass_names():
    assert parse_pass_list_str("FuseOps, QnnLegalize") == ["FuseOps", "QnnLegalize"]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_pass_list_str("QnnLegalizeTypo")


def test_disable_legalize_restores_qnn_callbacks():
    from tvm import relay
    from tvm.driver.tvmc.compiler import OptionallyDisableLegalize

    ops = [relay.op.get(name) for name in ("qnn.dense", "qnn.conv2d")]
    key = "FTVMQnnLegalize"
    assert all(op.get_attr(key) is not None for op in ops)
    with pytest.raises(RuntimeError, match="stop"):
        with OptionallyDisableLegalize(True):
            for op in ops:
                assert op.get_attr(key) is None
                assert op.get_attr("FTVMQnnCanonicalize") is not None
            raise RuntimeError("stop")
    assert all(op.get_attr(key) is not None for op in ops)


def test_selective_legalization():
    from tvm import relay
    from tvm.driver.tvmc.compiler import OptionallyDisableLegalize, add_legalize_args

    parser = argparse.ArgumentParser()
    add_legalize_args(parser)
    args = parser.parse_args(["--disable-legalize-ops=qnn.dense,qnn.abs"])
    with OptionallyDisableLegalize(args.disable_legalize, args.disable_legalize_ops):
        for name in ("qnn.dense", "qnn.abs"):
            assert relay.op.get(name).get_attr("FTVMQnnLegalize") is None
        assert relay.op.get("qnn.conv2d").get_attr("FTVMQnnLegalize") is not None
    for value in ["qnn.conv2d_transpose", "qnn.batch_matmul", "qnn.typo", ""]:
        with pytest.raises(SystemExit):
            parser.parse_args(["--disable-legalize-ops=" + value])


if __name__ == "__main__":
    tvm.testing.main()
