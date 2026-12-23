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

/*!
 * \file flex_packed_dense.cc
 * \brief Internal Relay operator for a selected FLEX contraction.
 */
#include <tvm/relay/op.h>
#include <tvm/relay/op_attr_types.h>

namespace tvm {
namespace relay {

struct FlexPackedDenseAttrs : public tvm::AttrsNode<FlexPackedDenseAttrs> {
  String kernel_id;
  String kernel_digest;
  String runtime_mode;

  TVM_DECLARE_ATTRS(FlexPackedDenseAttrs, "relay.attrs.FlexPackedDenseAttrs") {
    TVM_ATTR_FIELD(kernel_id).describe("Selected entry in the target catalog.");
    TVM_ATTR_FIELD(kernel_digest).describe("Content identity of the selected kernel.");
    TVM_ATTR_FIELD(runtime_mode).describe("Runtime checked during selection.");
  }
};

TVM_REGISTER_NODE_TYPE(FlexPackedDenseAttrs);

bool FlexPackedDenseRel(const Array<Type>& types, int num_inputs, const Attrs& attrs,
                        const TypeReporter& reporter) {
  ICHECK_EQ(types.size(), 3);
  const auto* a = types[0].as<TensorTypeNode>();
  const auto* b = types[1].as<TensorTypeNode>();
  if (a == nullptr || b == nullptr) return false;
  CHECK_EQ(a->shape.size(), 2) << "Expected [M, K] data";
  CHECK_EQ(b->shape.size(), 4) << "Expected [N/n, K/k, n, k] weights";
  CHECK(reporter->AssertEQ(a->shape[1], b->shape[1] * b->shape[3]))
      << "Inconsistent FLEX reduction extents";
  CHECK(a->dtype == b->dtype && (a->dtype == DataType::Int(8) || a->dtype == DataType::Float(32)))
      << "Expected matching int8 or float32 inputs";
  DataType out = a->dtype.is_float() ? a->dtype : DataType::Int(32);
  reporter->Assign(types[2], TensorType({a->shape[0], b->shape[0] * b->shape[2]}, out));
  return true;
}

RELAY_REGISTER_OP("nn.flex_packed_dense")
    .describe("Dense over a selected, tiled FLEX weight layout.")
    .set_attrs_type<FlexPackedDenseAttrs>()
    .set_num_inputs(2)
    .add_argument("data", "2D Tensor", "Input matrix.")
    .add_argument("weight", "4D Tensor", "Weight tiles.")
    .set_support_level(10)
    .add_type_rel("FlexPackedDense", FlexPackedDenseRel)
    .set_attr<TOpPattern>("TOpPattern", kOutEWiseFusable);

}  // namespace relay
}  // namespace tvm
