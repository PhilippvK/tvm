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
#include "cpu.h"

#include <string>

#include "aprofile.h"
#include "mprofile.h"

namespace tvm {
namespace target {
namespace parsers {
namespace cpu {

Optional<String> DetectSystemTriple() {
#ifdef TVM_LLVM_VERSION
  auto pf = tvm::runtime::Registry::Get("target.llvm_get_system_triple");
  ICHECK(pf != nullptr) << "The target llvm_get_system_triple was not found, "
                           "please compile with USE_LLVM = ON";
  return (*pf)();
#endif
  return {};
}

TargetJSON ParseTarget(TargetJSON target) {
  const bool flex = Downcast<Optional<String>>(target.Get("device")).value_or("") == "flex_cpu";
  if (flex) {
    // Resolve data before ISA inference so the triple and CPU can come from the profile.
    const auto* resolve = runtime::Registry::Get("target.flex_cpu.resolve");
    CHECK(resolve != nullptr) << "flex_cpu target construction requires the FLEX Python compiler";
    target = (*resolve)(target).operator TargetJSON();
  } else {
    CHECK(!target.count("profile") && !target.count("flex-profile-data") &&
          !target.count("intrinsics") && !target.count("flex-rvv-vlen"))
        << "FLEX profile, intrinsics and exact VLEN require -device=flex_cpu";
    if (target.count("keys")) {
      if (const auto* keys = target.at("keys").as<ArrayNode>()) {
        for (const ObjectRef& key : *keys) {
          CHECK(key.as<String>().value_or("") != "flex_cpu")
              << "The flex_cpu key requires -device=flex_cpu";
        }
      }
    }
  }

  String kind = Downcast<String>(target.Get("kind"));
  Optional<String> mtriple = Downcast<Optional<String>>(target.Get("mtriple"));
  Optional<String> mcpu = Downcast<Optional<String>>(target.Get("mcpu"));

  // Try to fill in the blanks by detecting target information from the system
  if (kind == "llvm" && !mtriple.defined() && !mcpu.defined()) {
    String system_triple = DetectSystemTriple().value_or("");
    target.Set("mtriple", system_triple);
  }

  if (mprofile::IsArch(target)) {
    target = mprofile::ParseTarget(target);
  } else if (aprofile::IsArch(target)) {
    target = aprofile::ParseTarget(target);
  }

  // Preserve hardware features while preventing ARM strategy keys from taking precedence.
  if (flex) {
    target.Set("keys", Array<String>{"flex_cpu", "cpu"});
  }
  return target;
}

}  // namespace cpu
}  // namespace parsers
}  // namespace target
}  // namespace tvm
