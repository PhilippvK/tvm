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
from tvm import tir
from .function_pass import prim_func_pass


def TFLiteDoubleRounding():
    """Lower signed int32 Q31 scaling using the two gemmlowp rounding stages.

    Install at phase zero with tir.add_lower_pass, before vectorization and
    target-specific intrinsic lowering. Applies to TVM-generated Q31 scaling,
    including per-axis shifts. External library calls have their own semantics.
    """
    @prim_func_pass(opt_level=0, name="TFLiteDoubleRounding")
    def transform(func, mod, ctx):
        def rewrite(call):
            name = getattr(call.op, "name", "")
            if name == "tir.q_multiply_shift":
                x, multiplier, q, shift = call.args
                left = tir.max(shift, 0)
                right = tir.max(-shift, 0)
            elif name == "tir.q_multiply_shift_per_axis":
                x, multiplier, left, right, q, use_left, use_right = call.args
                left = tir.Select(use_left, left, tir.const(0, left.dtype))
                right = tir.Select(use_right, right, tir.const(0, right.dtype))
            else:
                return None
            scalar_q = q.value if isinstance(q, tir.Broadcast) else q
            if not isinstance(scalar_q, tir.IntImm) or scalar_q.value != 31:
                return None
            wide = x.dtype.replace("int32", "int64")
            # QuantizeMultiplier flushes shifts below -31 to zero.
            amount = tir.min(right, 31)
            shifted = tir.shift_left(x, tir.min(left, 31))
            product = shifted.astype(wide) * multiplier.astype(wide)
            high = tir.min((product + (1 << 30)) >> 31, 2147483647)
            # Round the right shift to nearest, breaking ties away from zero.
            half = (tir.const(1, wide) << amount) >> 1
            negative_adjustment = (high < 0).astype(wide) * (amount > 0).astype(wide)
            rounded = (high + half - negative_adjustment) >> amount
            return tir.Select(right > 31, tir.const(0, x.dtype), rounded.astype(x.dtype))

        body = tir.stmt_functor.ir_transform(func.body, None, rewrite, ["tir.Call"])
        return func.with_body(body)

    return transform
