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
"""Portable M-profile dispatch must never pull in Arm C on a RISC-V target."""

import tvm
from tvm import relay


def test_portable_mprofile():
    data = relay.var("data", shape=(1, 4, 4, 8), dtype="int8")
    kernel = relay.var("kernel", shape=(1, 1, 8, 8), dtype="int8")
    conv = relay.nn.conv2d(
        data, kernel, kernel_size=(1, 1), channels=8, data_layout="NHWC",
        kernel_layout="HWOI", out_dtype="int32"
    )
    weight = relay.var("weight", shape=(8, 8), dtype="int8")
    dense = relay.nn.dense(relay.reshape(data, (16, 8)), weight, out_dtype="int32")
    for expr in (conv, dense):
        mod = tvm.IRModule.from_expr(expr)
        for target, portable in [
            ("c -keys=portable_mprofile,cpu -mcpu=generic-rv32", True),
            ("c -keys=arm_cpu,cpu -mcpu=cortex-m4", False),
        ]:
            with tvm.transform.PassContext(opt_level=3):
                factory = relay.build(mod, target=target)
            source = factory.get_lib().get_source()
            assert ("gemm_" in source) == (not portable), source
