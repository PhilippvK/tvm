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
import pytest

import tvm
from tvm.target import _ffi_api, codegen, Target

LLVM_VERSION = codegen.llvm_version_major()


def test_llvm_targets(capfd):

    ##
    ## check LLVM backend
    ##

    # check blank results
    assert len(codegen.llvm_get_targets())
    assert len(codegen.llvm_get_system_cpu())
    assert len(codegen.llvm_get_system_triple())
    assert len(codegen.llvm_get_system_x86_vendor())
    # check ffi vs python
    assert codegen.llvm_get_system_cpu() == _ffi_api.llvm_get_system_cpu()
    assert codegen.llvm_get_system_triple() == _ffi_api.llvm_get_system_triple()
    assert codegen.llvm_get_system_x86_vendor() == _ffi_api.llvm_get_system_x86_vendor()
    assert str(codegen.llvm_get_targets()) == str(_ffi_api.llvm_get_targets())

    tvm.target.codegen.llvm_get_cpu_features(
        tvm.target.Target("llvm -mtriple=x86_64-linux-gnu -mcpu=dummy")
    )
    expected_str = (
        " with `-mcpu=dummy` is not valid in "
        "`-mtriple=x86_64-linux-gnu`, using default `-mcpu=generic`"
    )
    readout_error = capfd.readouterr().err
    assert "Error: Using LLVM " in readout_error
    assert expected_str in readout_error


min_llvm_version, llvm_target, cpu_arch, cpu_features, is_supported = tvm.testing.parameters(
    (-1, "x86_64", "sandybridge", "sse4.1", True),
    (-1, "x86_64", "ivybridge", ["sse4.1", "ssse3"], True),
    (-1, "x86_64", "ivybridge", ["sse4.1", "ssse3", "avx512bw"], False),
    # 32bit vs 64bit
    (-1, "aarch64", "cortex-a55", "neon", True),
    (-1, "aarch64", "cortex-a55", "dotprod", True),
    (-1, "aarch64", "cortex-a55", "dsp", False),
    (-1, "arm", "cortex-a55", "dsp", True),
    (-1, "aarch64", "cortex-a55", ["neon", "dotprod"], True),
    (-1, "aarch64", "cortex-a55", ["neon", "dotprod", "dsp"], False),
    (-1, "arm", "cortex-a55", ["neon", "dotprod"], True),
    (-1, "aarch64", "cortex-a55", ["neon", "dotprod", "dsp"], False),
    (-1, "arm", "cortex-a55", ["neon", "dotprod", "dsp"], True),
)


def test_target_features(min_llvm_version, llvm_target, cpu_arch, cpu_features, is_supported):

    target = Target("llvm -mtriple=%s-- -mcpu=%s" % (llvm_target, cpu_arch))

    ##
    ## legalize llvm_target
    ##

    assert llvm_target in codegen.llvm_get_targets()

    ##
    ## legalize cpu_arch
    ##

    ### with context
    with target:
        assert cpu_arch in codegen.llvm_get_cpu_archlist()
    ### no context but with expicit target
    assert cpu_arch in codegen.llvm_get_cpu_archlist(target)
    # check ffi vs python
    assert str(codegen.llvm_get_cpu_archlist(target)) == str(_ffi_api.llvm_get_cpu_archlist(target))

    ##
    ## check has_features
    ##

    ### with context
    with target:
        assert codegen.llvm_cpu_has_features(cpu_features) == is_supported
    ### no context but with expicit target
    assert codegen.llvm_cpu_has_features(cpu_features, target) == is_supported
    # check ffi vs python
    for feat in cpu_features:
        assert str(codegen.llvm_cpu_has_features(feat, target)) == str(
            _ffi_api.llvm_cpu_has_feature(feat, target)
        )


def test_c_target_cpu_features(capfd):
    # Explicit targets and Target.current() must never infer the host CPU for C.
    with Target("c -mcpu=generic-rv32") as target:
        assert not codegen.llvm_get_cpu_features(target)
        assert not codegen.llvm_get_cpu_features()
        assert not codegen.target_has_features("sse4.2")
    with Target("c -mtriple=riscv32-unknown-elf -mcpu=generic-rv32") as target:
        for query in (codegen.target_has_features, codegen.llvm_cpu_has_features):
            assert not query("sse4.2", target)
            assert not query("sse4.2")
        if "riscv32" in codegen.llvm_get_targets() and LLVM_VERSION >= 22:
            assert codegen.target_has_features("32bit", target)
            assert codegen.target_has_features("32bit")
    assert "not a recognized processor" not in capfd.readouterr().err


@pytest.mark.skipif(
    LLVM_VERSION < 22 or "riscv32" not in codegen.llvm_get_targets(),
    reason="Requires RISC-V GlobalISel on LLVM 22+",
)
def test_riscv_global_isel():
    a = tvm.te.placeholder((256,), dtype="int8")
    b = tvm.te.compute(a.shape, lambda i: a[i] + tvm.tir.const(1, "int8"))
    func = tvm.te.create_prim_func([a, b])

    def build(options):
        return tvm.build(func, target=Target("llvm -mtriple=riscv32-unknown-elf -mattr=+m " + options))

    default = build("")
    assert "global-isel" not in default.get_source("ll")
    dag = default.get_source("asm")
    gisel = build("-global-isel=1")
    assert "-global-isel=1 -global-isel-abort=2" in gisel.get_source("ll")
    # Exercise emission from serialized metadata, including the early VLEN probe.
    assert gisel.get_source("asm") != dag
    assert build("-global-isel=0").get_source("asm") == dag
    silent = build("-global-isel=1 -global-isel-abort=0")
    assert "-global-isel-abort=0" in silent.get_source("ll")
    assert silent.get_source("asm") == gisel.get_source("asm")
    for options in ("-global-isel=2", "-global-isel=1 -global-isel-abort=3", "-global-isel-abort=1"):
        with pytest.raises(tvm.error.TVMError, match="global-isel"):
            build(options)
