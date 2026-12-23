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
#include <tvm/ir/name_supply.h>
#include <tvm/meta_schedule/extracted_task.h>
#include <tvm/relay/expr.h>
#include <tvm/relay/expr_functor.h>
#include <tvm/relay/function.h>
#include <tvm/target/target.h>

#include <numeric>

#include "../../meta_schedule/module_equality.h"
#include "../../te/operation/create_primfunc.h"
#include "./te_compiler_cache.h"
#include "./utils.h"

namespace tvm {
namespace relay {
namespace backend {

class OpCounter : public ExprVisitor {
 public:
  static size_t GetOpCount(relay::Function func) {
    OpCounter counter;
    counter(func->body);
    return counter.count;
  }

 private:
  void VisitExpr_(const CallNode* call) final {
    if (call->op->IsInstance<OpNode>()) {
      ++count;
    }
    ExprVisitor::VisitExpr_(call);
  }

  size_t count{0};
};

Array<meta_schedule::ExtractedTask> ExtractTask(IRModule mod, Target target,
                                                Map<String, runtime::NDArray> params,
                                                String mod_eq_name, bool multi_dispatch) {
  using meta_schedule::ExtractedTask;
  using meta_schedule::ModuleEqual;
  using meta_schedule::ModuleHash;
  backend::BindParamsInModule(mod, params);
  // is_vm=true for backward compatibility
  Array<Pass> pass_seqs = relay::backend::GetPassPrefix(/*is_homogenous=*/true, /*is_vm=*/true);
  pass_seqs.push_back(transform::FuseOps());

  mod = transform::Sequential(pass_seqs)(std::move(mod));

  std::vector<ExtractedTask> tasks;

  auto mod_eq = meta_schedule::ModuleEquality::Create(mod_eq_name);

  std::unordered_map<IRModule, ExtractedTask, ModuleHash, ModuleEqual> cache(
      /*bucket_count*/ 0, ModuleHash(*mod_eq), ModuleEqual(*mod_eq));

  // std::vector<std::tuple<std::string, Function, std::vector<IRModule>>> lower_results;
  // std::vector<std::tuple<std::string, Function, IRModule>> lower_results;
  std::vector<std::tuple<std::string, Function, Array<IRModule>>> lower_results;

  NameSupply constant_name_supply;

  PostOrderVisit(mod->Lookup("main"), [&](const Expr& exp) {
    if (exp->IsInstance<FunctionNode>()) {
      Function relay_func = Downcast<Function>(exp);
      if (!relay_func->HasNonzeroAttr(attr::kPrimitive)) {
        return;
      }
      bool emitted = false;
      // The legacy list below only describes x86 and ARM strategies. FLEX
      // currently has one scalar candidate. Lower it without forcing a name.
      if (multi_dispatch && target->GetAttr<String>("device").value_or("") != "flex_cpu") {
        Array<IRModule> tir_mods;
        Array<String> used_impls;
        std::string fused_name_for_task;
        bool have_name = false;
        // TODO: impl names by func? -> how?
        // Array<String> impl_names = {"dense.generic", "dense_nopack.x86", "dense_pack.x86"};
        // Array<String> impl_names = {"dense.generic"};
        // Array<String> impl_names = {"dense_nopack.x86"};
        // Array<String> impl_names = {"dense_pack.x86"};
        // Array<String> impl_names = {"dense_gemm_i8i8i32.arm_cpu"};
        // Array<String> impl_names = {"dense.generic", "dense_nopack.x86", "dense_ime_packed.arm_cpu", "conv2d_nhwc_dsp.arm_cpu"};
        // Array<String> impl_names = {"conv2d_nhwc_hwoi_ime_packed.arm_cpu"};
        Array<String> impl_names = {"dense.generic", "dense_nopack.x86", "dense_pack.x86", "dense_ime_packed.arm_cpu", "conv2d_nhwc_dsp.arm_cpu", "conv2d_nhwc_hwoi_ime_packed.arm_cpu"};
        // std::vector<IRModule> tir_mods;
        for (String impl_name : impl_names) {
          // auto ctx = transform::PassContext::Create();
          auto ctx = transform::PassContext::Current();
          ctx->config.Set("relay.backend.force_op_impl_name", impl_name);
          // TODO: unset?

          With<transform::PassContext> scope(ctx);

          bool ignore_err = true;  // TODO: expose?
          try {
            auto [f, fused_name] = tec::LowerToPrimFunc(relay_func, target, constant_name_supply);
            if (!f) {
              continue;
            }
            if (!have_name) {
              fused_name_for_task = fused_name;
              have_name = true;
            }
            IRModule tir_mod = PrimFuncToIRModule(f.value());
            tir_mods.push_back(tir_mod);
            used_impls.push_back(impl_name);
          } catch (const dmlc::Error& e) {
            LOG(WARNING) << "Skipping impl " << impl_name << ": " << e.what();
            if (!ignore_err) {
                throw;
            }
          }
        }
        if (!tir_mods.empty()) {
          lower_results.push_back({fused_name_for_task, relay_func, tir_mods});
          emitted = true;
        }
      }
      if (!emitted) {
        auto [f, fused_name] = tec::LowerToPrimFunc(relay_func, target, constant_name_supply);
        if (f) {
          IRModule tir_mod = PrimFuncToIRModule(f.value());
          // std::vector<IRModule> tir_mods;
          // tir_mods.push_back(tir_mod);
          // lower_results.push_back(std::make_tuple(fused_name, relay_func, tir_mods));
          // lower_results.push_back(std::make_tuple(fused_name, relay_func, tir_mod));
          lower_results.push_back({fused_name, relay_func, {tir_mod}});
        }
      }

    }
  });

  std::vector<int> indices(lower_results.size());
  std::iota(indices.begin(), indices.end(), 0);

  if (mod_eq_name == "anchor-block") {
    std::vector<size_t> op_counts(lower_results.size());
    for (size_t i = 0; i < op_counts.size(); ++i) {
      op_counts[i] = OpCounter::GetOpCount(std::get<1>(lower_results[i]));
    }

    // When anchor-block based equality is used, tuning tasks "nn_conv2d_add_nn_relu" and
    // "nn_conv2d_add_add_nn_relu", for example, can be identified as equal. Thus, one of
    // them will be filtered by the cache below.
    //
    // To make sure that we tune "nn_conv2d_add_nn_relu" and not "nn_conv2d_add_add_nn_relu",
    // we sort the TE lowering results based on the number of relay ops. This way,
    // "nn_conv2d_add_nn_relu" will be added to the cache first, and "nn_conv2d_add_add_nn_relu"
    // will be filtered.
    std::sort(indices.begin(), indices.end(),
              [&op_counts](int i1, int i2) { return op_counts[i1] < op_counts[i2]; });
  }

  for (auto i : indices) {
    // const auto& [fused_name, relay_func, tir_mod] = lower_results[i];
    const auto& [fused_name, relay_func, tir_mods] = lower_results[i];

    ICHECK_GT(tir_mods.size(), 0);

    // Prototype cache key: first dispatched candidate.
    IRModule cache_key = tir_mods[0];

    // auto it = cache.find(tir_mod);
    auto it = cache.find(cache_key);
    if (it != cache.end()) {
      it->second->weight += 1;
      continue;
    }
    // Note that the cache is key-ed on the tir mod, rather than the relay mod
    IRModule relay_mod({{GlobalVar(fused_name), relay_func}});
    String group = "";
    // ExtractedTask task(fused_name, group, relay_mod, target, {tir_mod}, 1);
    ExtractedTask task(fused_name, group, relay_mod, target, {tir_mods}, 1);
    tasks.push_back(task);
    // cache.emplace(tir_mod, task);
    cache.emplace(cache_key, task);
  }

  // Tasks are extracted via post order visit, return the reversed list.
  std::reverse(tasks.begin(), tasks.end());
  NameSupply name_supply;
  for (ExtractedTask task : tasks) {
    task->task_name = name_supply->FreshName(task->task_name);
  }
  return tasks;
}

TVM_REGISTER_GLOBAL("relay.backend.MetaScheduleExtractTask").set_body_typed(ExtractTask);

// FLEX supplies typed primitive boundaries. Preserve one result per input component:
// a TIR-only cache here would erase the caller's source and implementation mapping.
Array<meta_schedule::ExtractedTask> ExtractFlexPrimitives(Array<Function> functions,
                                                          Target target) {
  ICHECK_EQ(target->GetAttr<String>("device").value_or(""), "flex_cpu");
  Array<meta_schedule::ExtractedTask> results;
  for (const Function& func : functions) {
    ICHECK(func->HasNonzeroAttr(attr::kPrimitive));
    auto [f, name] = tec::LowerToPrimFunc(func, target, NameSupply());
    ICHECK(f.defined()) << "Cannot lower FLEX primitive " << name;
    IRModule relay_mod({{GlobalVar(name), func}});
    results.push_back(meta_schedule::ExtractedTask(name, "", relay_mod, target,
                                                   {PrimFuncToIRModule(f.value())}, 1));
  }
  return results;
}

TVM_REGISTER_GLOBAL("relay.backend.FlexExtractPrimitives").set_body_typed(ExtractFlexPrimitives);

}  // namespace backend
}  // namespace relay
}  // namespace tvm
