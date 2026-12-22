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
"""The CPU driver needs no implicit GPU catalog while registering host intrinsics."""

import os
import subprocess
import sys
import textwrap

import pytest


def test_cpu_imports():
    code = textwrap.dedent(
        """
        import sys
        import tvm
        tvm.support.libinfo = lambda: {"USE_CUDA": "OFF", "USE_ROCM": "OFF"}
        import tvm.tir.tensor_intrin
        for arch in ("cuda", "rocm"):
            assert f"tvm.tir.tensor_intrin.{arch}" not in sys.modules
        for arch in ("arm_cpu", "hexagon", "x86", "riscv_cpu"):
            assert f"tvm.tir.tensor_intrin.{arch}" in sys.modules
        assert tvm.get_global_func("tir.tensor_intrin.register_rvv_isa_intrinsics")
        """
    )
    env = dict(os.environ)
    env.pop("TVM_SKIP_GPU_INTRINSICS", None)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "setting, cuda, rocm, expected",
    [
        (None, "OFF", "OFF", True),
        (None, "ON", "OFF", False),
        (None, "OFF", "/opt/rocm", False),
        ("0", "OFF", "OFF", False),
        ("1", "ON", "ON", True),
    ],
)
def test_registration_policy(monkeypatch, setting, cuda, rocm, expected):
    import tvm
    from tvm.tir import tensor_intrin

    if setting is None:
        monkeypatch.delenv("TVM_SKIP_GPU_INTRINSICS", raising=False)
    else:
        monkeypatch.setenv("TVM_SKIP_GPU_INTRINSICS", setting)
    monkeypatch.setattr(tvm.support, "libinfo", lambda: {"USE_CUDA": cuda, "USE_ROCM": rocm})
    assert tensor_intrin._skip_gpu_intrinsics() is expected
