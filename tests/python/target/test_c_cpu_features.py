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

"""LLVM 18 controls for the C target triple, including ambient queries."""

import pytest
import tvm.testing
from tvm.target import Target, codegen


@tvm.testing.requires_llvm
@pytest.mark.parametrize("raw", ["c", "c -mtriple=default", "c -mcpu=generic-rv32"])
def test_c_without_triple_has_no_host_capabilities(raw):
    with Target(raw) as t:
        for obj in (None, t):
            assert not codegen.llvm_get_cpu_features(obj)
            assert not codegen.llvm_get_cpu_archlist(obj)
            assert not codegen.target_has_features("sse2", obj)
            assert not codegen.llvm_cpu_has_features("sse2", obj)


@tvm.testing.requires_llvm
def test_c_feature_queries_honor_explicit_and_ambient_triples():
    if "x86_64" not in codegen.llvm_get_targets():
        pytest.skip("This positive control requires the x86 LLVM backend")
    cpu = Target("c -mtriple=x86_64-linux-gnu -mcpu=penryn")
    with Target("c"):
        assert codegen.target_has_features("sse4.1", cpu)
        assert not codegen.target_has_features("sse4.1")
    with cpu:
        assert codegen.target_has_features("sse4.1")
        assert codegen.llvm_cpu_has_features("sse4.1")
        assert not codegen.target_has_features("sse4.1", Target("c"))
        assert "penryn" in codegen.llvm_get_cpu_archlist()
