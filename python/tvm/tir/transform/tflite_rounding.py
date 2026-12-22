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
"""Optional TFLite double rounding for signed Q31 multiply/shift intrinsics."""
from . import _ffi_api


def TFLiteDoubleRounding():
    """Lower signed int32 Q31 scaling using the two gemmlowp rounding stages.

    Enabled by tir.tflite_double_rounding after TIR common subexpression elimination.
    External library calls have their own semantics.
    """
    return _ffi_api.TFLiteDoubleRounding()
