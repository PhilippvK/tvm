/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#include <tvm/runtime/registry.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

#include <limits>

namespace tvm {
namespace tir {
namespace transform {

class TFLiteRoundingMutator : public StmtExprMutator {
  PrimExpr VisitExpr_(const CallNode* op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    const auto* call = expr.as<CallNode>();
    bool per_axis = call->op.same_as(builtin::q_multiply_shift_per_axis());
    if (!per_axis && !call->op.same_as(builtin::q_multiply_shift())) return expr;

    const auto& args = call->args;
    PrimExpr q = args[per_axis ? 4 : 2];
    if (const auto* broadcast = q.as<BroadcastNode>()) q = broadcast->value;
    if (!is_const_int(q, 31) || args[0].dtype().element_of() != DataType::Int(32)) return expr;

    PrimExpr left, right;
    if (per_axis) {
      left = Select(args[5], args[2], make_zero(args[2].dtype()));
      right = Select(args[6], args[3], make_zero(args[3].dtype()));
    } else {
      left = max(args[3], 0);
      right = max(-args[3], 0);
    }
    DataType wide = DataType::Int(64, args[0].dtype().lanes());
    // Even a zero-bit signed left shift of a negative value is undefined in C.
    // Shift a positive INT64 one instead. Scaling any INT32 by at most 2^31
    // fits in INT64. Narrow before the Q31 product to retain its input width.
    PrimExpr factor = make_const(wide, 1) << min(left, 31);
    PrimExpr shifted = cast(args[0].dtype(), cast(wide, args[0]) * factor);
    PrimExpr product = cast(wide, shifted) * cast(wide, args[1]);
    // Saturating rounding doubling high multiply, including INT_MIN * INT_MIN.
    PrimExpr high = min((product + (1 << 30)) >> 31, std::numeric_limits<int32_t>::max());
    // RoundingDivideByPOT rounds halfway cases away from zero.
    PrimExpr amount = min(right, 31);
    PrimExpr half = (make_const(wide, 1) << amount) >> 1;
    PrimExpr correction = cast(wide, high < 0) * cast(wide, amount > 0);
    PrimExpr rounded = cast(args[0].dtype(), (high + half - correction) >> amount);
    return Select(right > 31, make_zero(rounded.dtype()), rounded);
  }
};

Pass TFLiteDoubleRounding() {
  auto transform = [](PrimFunc func, IRModule, PassContext) {
    auto* node = func.CopyOnWrite();
    node->body = TFLiteRoundingMutator()(node->body);
    return func;
  };
  return CreatePrimFuncPass(transform, 0, "TFLiteDoubleRounding", {});
}

TVM_REGISTER_GLOBAL("tir.transform.TFLiteDoubleRounding").set_body_typed(TFLiteDoubleRounding);

}  // namespace transform
}  // namespace tir
}  // namespace tvm
