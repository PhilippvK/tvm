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
# pylint: disable=unused-import
"""Intrinsics for tensorization.

CPU-only builds defer CUDA and ROCm registration until explicitly requested.
Set TVM_SKIP_GPU_INTRINSICS=0 before importing this package to preload both
catalogs, or 1 to defer them even in a GPU-enabled build.
"""
import os as _os
from importlib import import_module as _import_module

from tvm import support as _support

from . import arm_cpu, x86, hexagon, riscv_cpu


def _skip_gpu_intrinsics():
    setting = _os.environ.get("TVM_SKIP_GPU_INTRINSICS")
    if setting is not None:
        if setting not in ("0", "1"):
            raise ValueError("TVM_SKIP_GPU_INTRINSICS must be 0 or 1")
        return setting == "1"
    build = _support.libinfo()
    return all(build.get(key, "OFF") in ("OFF", "0", "FALSE") for key in ("USE_CUDA", "USE_ROCM"))


if not _skip_gpu_intrinsics():
    from . import cuda, rocm


def __getattr__(name):
    """Keep direct access such as tensor_intrin.cuda available when deferred."""
    if name in ("cuda", "rocm"):
        return _import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
