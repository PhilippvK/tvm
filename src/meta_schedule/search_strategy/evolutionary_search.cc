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
#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

#include "../module_equality.h"
#include "../utils.h"

#define TVM_META_SCHEDULE_CHECK_PROB_RANGE(p, name)                               \
  CHECK(0.0 <= (p) && (p) <= 1.0) << "ValueError: name should be within [0, 1], " \
                                  << "but get `" << #p << " = " << (p) << '\'';

namespace tvm {
namespace meta_schedule {

using tir::Schedule;
using MutatorWeights = std::vector<std::pair<Mutator, FloatImm>>;

/**************** Data Structure ****************/

/*! \brief An auxiliary data structure to help deduplicate IRModules */
class IRModuleSet {
 public:
  explicit IRModuleSet(const ModuleEquality& mod_eq)
      : tab_(/*bucket_count*/ 0, ItemHash(), ItemEqual(mod_eq)) {}

  /*! \brief Add an IRModule to the set */
  void Add(const IRModule& mod, size_t shash) { tab_.insert(Item{mod, shash}); }
  /*! \brief Check if the IRModule is in the set */
  bool Has(const IRModule& mod, size_t shash) const { return tab_.count(Item{mod, shash}); }
  size_t Size() const { return tab_.size(); }

 private:
  struct Item {
    IRModule mod;
    size_t shash;
  };
  struct ItemHash {
    size_t operator()(const Item& hash) const { return hash.shash; }
  };
  struct ItemEqual {
    explicit ItemEqual(const ModuleEquality& mod_eq) : mod_eq_(mod_eq) {}
    ItemEqual& operator=(const ItemEqual& other) { return *this; }

    bool operator()(const Item& lhs, const Item& rhs) const {
      return lhs.shash == rhs.shash && mod_eq_.Equal(lhs.mod, rhs.mod);
    }

    const ModuleEquality& mod_eq_;
  };

  std::unordered_set<Item, ItemHash, ItemEqual> tab_;
};

/*!
 * \brief A heap with a size up-limit. If overflow happens, it evicted the worst items.
 * \note It maintains a min heap in terms of `Item::score`. Therefore, when
 * overflow happens, the element evicted is the one with the min `Item::score`.
 * As time goes, the elements in the heap are going to be larger.
 */
class SizedHeap {
 public:
  struct Item {
    Schedule sch;
    double score;
    int space_idx;
    bool operator<(const Item& other) const { return score > other.score; }
  };

  /*!
   * \brief Constructor
   * \param size_limit The up-limit of the heap size
   */
  explicit SizedHeap(int size_limit) : size_limit(size_limit) { heap.reserve(size_limit); }

  /*!
   * \brief Push the specific item to the heap if its key did not appears in the heap
   * \param item The item to be pushed
   */
  size_t Size() { return heap.size(); }
  void Push(Schedule sch, double score, int space_idx) {
    int size = heap.size();
    if (size < size_limit) {
      // Heap is not full, just push
      heap.emplace_back(Item{sch, score, space_idx});
      std::push_heap(heap.begin(), heap.end());
    } else if (score > heap.front().score) {
      // if the item is better than the worst one in the heap, we can safely kick it out
      std::pop_heap(heap.begin(), heap.end());
      heap.back() = {sch, score, space_idx};
      std::push_heap(heap.begin(), heap.end());
    }
    // Otherwise, the item is worse than any other element in the heap
  }

  /*! \brief Up-limit of the heap size */
  int size_limit;
  /*! \brief The heap, the worse the topper */
  std::vector<Item> heap;
};

struct PerThreadData {
  IRModule mod{nullptr};
  TRandState rand_state{-1};
  std::function<int32_t()> trace_sampler = nullptr;
  std::function<Optional<Mutator>()> mutator_sampler = nullptr;

  /*!
   * \brief Set the value for the trace and mutator samplers per thread.
   * \param scores The predicted score for the given samples.
   * \param genetic_mutate_prob The probability of mutation.
   * \param mutator_probs The probability of each mutator in sampling order.
   */
  void Set(const std::vector<double>& scores, double genetic_mutate_prob,
           const MutatorWeights& mutator_probs) {
    trace_sampler = tir::MakeMultinomialSampler(&rand_state, scores);
    mutator_sampler = MakeMutatorSampler(genetic_mutate_prob, mutator_probs, &rand_state);
  }

 private:
  /*!
   * \brief Create a sampler function that picks mutators according to the mass function
   * \param rand_state The random state for sampling
   * \return The sampler created
   */
  static std::function<Optional<Mutator>()> MakeMutatorSampler(
      double genetic_mutate_prob,           //
      const MutatorWeights& mutator_probs,  //
      TRandState* rand_state) {
    std::vector<Optional<Mutator>> mutators;
    std::vector<double> masses;
    mutators.push_back(NullOpt);
    masses.push_back(1.0 - genetic_mutate_prob);
    double total_mass_mutator = 0.0;
    if (genetic_mutate_prob > 0) {
      for (const auto& kv : mutator_probs) {
        Mutator mutator = kv.first;
        double mass = kv.second->value;
        total_mass_mutator += mass;
        mutators.push_back(mutator);
        masses.push_back(mass * genetic_mutate_prob);
      }
    }
    // Normalize the sum to 1.0
    if (total_mass_mutator == 0.0) {
      masses[0] = 1.0;
      for (int i = 1, n = masses.size(); i < n; ++i) {
        masses[i] = 0.0;
      }
    } else if (total_mass_mutator != 1.0) {
      for (int i = 1, n = masses.size(); i < n; ++i) {
        masses[i] /= total_mass_mutator;
      }
    }
    return [idx_sampler = tir::MakeMultinomialSampler(rand_state, masses),
            mutators = std::move(mutators)]() -> Optional<Mutator> {
      int i = idx_sampler();
      return mutators[i];
    };
  }
};

struct ConcurrentBitmask {
  /*! The bit width. */
  static constexpr const int kBitWidth = 64;
  /*! \brief The size of the concurrent bitmask. */
  int size;
  /*! \brief The bitmasks. */
  std::vector<uint64_t> bitmask;
  /*! \brief The mutexes, one per kBitWidth(64 here) bitmasks. */
  std::vector<std::mutex> mutexes;

  /*!
   * \brief Constructor
   * \param n The total slots managed by the concurrent bitmask.
   */
  explicit ConcurrentBitmask(int n)
      : size((n + kBitWidth - 1) / kBitWidth), bitmask(size, 0), mutexes(size) {}
  /*!
   * \brief Query and mark the given index if not visited before.
   * \param x The index to concurrently check if used. If not, mark as used.
   * \return Whether the index has been used before.
   */
  bool QueryAndMark(int x) {
    constexpr uint64_t one = 1;
    std::unique_lock<std::mutex> lock(mutexes[x / kBitWidth]);
    if (bitmask[x / kBitWidth] & (one << (x % kBitWidth))) {
      return false;
    } else {
      bitmask[x / kBitWidth] |= one << (x % kBitWidth);
      return true;
    }
  }
};

/**************** Util Functions ****************/

/*!
 * \brief Assemble measure candidates from the given candidate traces.
 * \param traces The picked candidate traces.
 * \return The assembled measure candidates.
 */
Array<MeasureCandidate> AssembleCandidates(const std::vector<std::pair<Schedule, int>>& picks) {
  // LOG(INFO) << "AssembleCandidates";
  Array<MeasureCandidate> measure_inputs;
  measure_inputs.reserve(picks.size());
  for (const std::pair<Schedule, int>& temp : picks) {
    Schedule sch = temp.first;
    int space_idx = temp.second;
    // LOG(INFO) << "space_idx=" << space_idx;
    measure_inputs.push_back(
        MeasureCandidate(sch, ArgInfo::FromEntryFunc(sch->mod(), /*remove_preproc=*/true), space_idx));
  }
  return measure_inputs;
}

/*!
 * \brief Predict the normalized score of each candidate.
 * \param candidates The candidates for prediction
 * \param task The search task
 * \param space The search space
 * \return The normalized score in the prediction
 */
std::vector<double> PredictNormalizedScore(const std::vector<std::pair<Schedule, int>>& candidates,
                                           const TuneContext& context,
                                           const CostModel& cost_model) {
  auto _ = Profiler::TimedScope("EvoSearch/Evolve/PredictNormalizedScore");
  ICHECK(!candidates.empty()) << "Candidates given for score prediction can not be empty list!";
  std::vector<double> scores = cost_model->Predict(context, AssembleCandidates(candidates));
  for (double& score : scores) {
    score = std::max(0.0, score);
  }
  return scores;
}

/**************** Evolutionary Search ****************/

/*!\brief A search strategy that generates measure candidates using evolutionary search. */
class EvolutionarySearchNode : public SearchStrategyNode {
 public:
  /*! \brief The state of the search strategy. */
  struct State {
    /*! \brief The search strategy itself */
    EvolutionarySearchNode* self;
    /*! \brief The number of total trials. */
    int max_trials;
    /*! \brief The number of trials per iteration. */
    int num_trials_per_iter;
    /*! \brief `[st, ed)` are the indices of the next batch of candidates. */
    int st;
    /*! \brief `[st, ed)` are the indices of the next batch of candidates. */
    int ed;
    /*! \brief The counter of returning empty results. */
    int num_empty_iters;
    /*! \brief The design spaces. Decisions are not used so traces only. */
    Array<tir::Trace> design_spaces;
    /*! \brief TODO. */
    std::vector<std::pair<Schedule, int>> pool_;
    Array<Integer> design_spaces_mask;
    /*! \brief Pre thread data including module to be tuned and random state. */
    std::vector<PerThreadData> per_thread_data_;
    /*!
     * \brief The workloads that are already measured.
     * TODO(junrushao1994): add records from the database to avoid re-measuring.
     * */
    IRModuleSet measured_workloads_;
    /*! \brief A Database for selecting useful candidates. */
    Database database_{nullptr};
    /*! \brief A cost model helping to explore the search space */
    CostModel cost_model_{nullptr};
    /*! \brief The token registered for the given workload in database. */
    Workload token_{nullptr};

    explicit State(EvolutionarySearchNode* self, int max_trials, int num_trials_per_iter,
                   Array<Schedule> design_space_schedules, Database database, CostModel cost_model)
        : self(self),
          max_trials(max_trials),
          num_trials_per_iter(num_trials_per_iter),
          st(0),
          ed(num_trials_per_iter),
          num_empty_iters(0),
          measured_workloads_(database->GetModuleEquality()) {
      design_spaces.reserve(design_space_schedules.size());
      design_spaces_mask.reserve(design_space_schedules.size());
      for (const Schedule& space : design_space_schedules) {
        design_spaces.push_back(space->trace().value()->Simplified(true));
        design_spaces_mask.push_back(1);
      }
      const TuneContextNode* ctx = self->ctx_;
      IRModule mod = ctx->mod.value();
      this->per_thread_data_.resize(ctx->num_threads);
      for (PerThreadData& data : this->per_thread_data_) {
        data.mod = DeepCopyIRModule(mod);
        data.rand_state = ForkSeed(&self->rand_state_);
      }
      this->database_ = database;
      // collect all already measured trials from db (TODO: filter by target!)
      // auto recs = database->GetAllTuningRecords();
      // for (auto rec : recs) {
      //   // LOG(INFO) << "rec=" << rec;
      //   if (!rec->IsValid()) continue;
      //   // LOG(INFO) << "valid";
      //   // LOG(INFO) << "rec->workload->mod=" << rec->workload->mod;
      //   // ThreadedTraceApply pp(self->postprocs_);
      //   // ThreadedTraceApply pp({});
      //   // const IRModule& mod = rec->workload->mod;
      //   // tir::Trace trace = rec->trace
      //   // if (Optional<Schedule> sch = pp.Apply(mod, rec->trace, rand_state)) {
      //   //   result = sch.value();
      //   // } else {
      //   //   LOG(FATAL) << "ValueError: Cannot postprocess the trace:\n" << rec->trace;
      //   //   throw;
      //   // }
      //   tir::Schedule sch =
      //       tir::Schedule::Traced(rec->workload->mod, -1, 0, tir::ScheduleErrorRenderLevel::kDetail);
      //   // LOG(INFO) << "sch=" << sch;
      //   rec->trace->ApplyToSchedule(sch, false, nullptr);
      //   // LOG(INFO) << "sch2=" << sch;
      //   IRModule mod = sch->mod();
      //   // LOG(INFO) << "mod=" << mod;
      //   size_t shash = ModuleHash(mod);
      //   // LOG(INFO) << "shash=" << shash;
      //   if (!measured_workloads_.Has(mod, shash)) {
      //     // LOG(INFO) << "not exists! adding...";
      //     measured_workloads_.Add(mod, shash);
      //   }
      // }
      this->cost_model_ = cost_model;
      this->token_ = database->CommitWorkload(mod);
    }

    /*!
     * \brief Pick up best candidates from database.
     * \param num The number of traces to produce.
     * \return The picked best candidates.
     */
    inline std::vector<std::pair<Schedule, int>> PickBestFromDatabase(int num);
    /*!
     * \brief Sample the initial population from previous measured results and randomly generated
     *  traces via trace replaying.
     * \param num The number of traces to produce.
     * \return The initial population of traces sampled.
     */
    inline std::vector<std::pair<Schedule, int>> SampleInitPopulation(int num);
    /*!
     * \brief Evolve the initial population using mutators and samplers.
     * \param population The initial population of traces sampled.
     * \param num The number of traces to produce.
     * \return The evolved traces from initial population.
     */
    inline std::vector<std::pair<Schedule, int>> EvolveWithCostModel(std::vector<std::pair<Schedule, int>> population, int num);
    /*!
     * \brief Pick final candidates from the given initial population and bests of evolved ones.
     * \param inits The initial population of traces sampled.
     * \param bests The best candidates predicted from evolved traces.
     * \param num The number of traces to produce.
     * \return The final picked candidates with a ratio of both.
     */
    inline std::vector<std::pair<Schedule, int>> PickWithEpsGreedy(const std::vector<std::pair<Schedule, int>>& inits,
                                                   const std::vector<std::pair<Schedule, int>>& bests, int num);
    /*! \brief An interface method to be called by it's counterpart in EvolutionarySearchNode */
    inline Optional<Array<MeasureCandidate>> GenerateMeasureCandidates();
    /*! \brief An interface method to be called by it's counterpart in EvolutionarySearchNode */
    inline void NotifyRunnerResults(const Array<MeasureCandidate>& measure_candidates,
                                    const Array<RunnerResult>& results);
    /*!
     * \brief Compute the hash for the given module.
     * \param mod The input TIR module.
     * \return The calculated hash.
     */
    inline size_t ModuleHash(const IRModule& mod) const;
  };

  /*! \brief The tuning context of the evolutionary search strategy. */
  const TuneContextNode* ctx_{nullptr};
  /*! \brief The postprocessors */
  Array<Postproc> postprocs_;
  /*! \brief The mutators and their probability. */
  MutatorWeights mutator_probs_;
  /*! \brief The random state. To be initialized with TuneContext. */
  TRandState rand_state_;
  /*! \brief The state of the search strategy. */
  std::unique_ptr<State> state_ = nullptr;

  /*** Configuration: global ***/
  /*! \brief The population size in the evolutionary search. */
  int population_size;
  /*!
   * \brief The maximum number of iterations before early stopping to confirm the search space is
   * exhausted
   */
  int num_empty_iters_before_early_stop;
  /*** Configuration: the initial population ***/
  /*! \brief The ratio of measured states used in the initial population */
  double init_measured_ratio;
  /*! \brief The minimal size of unmeasured population in the initial sampling.*/
  int init_min_unmeasured;
  /*! \brief The maximum number of failure during initial sampling. */
  int max_fail_count;
  /*** Configuration: evolution ***/
  /*! \brief The number of iterations performed by generic algorithm. */
  int genetic_num_iters;
  /*! \brief The probability to perform mutation */
  double genetic_mutate_prob;
  /*! \brief The maximum number to try evolving the given trace. */
  int genetic_max_fail_count;
  /*** Configuration: pick states for measurement ***/
  /*! \brief The ratio of measurements to use randomly sampled states. */
  double eps_greedy;

  void VisitAttrs(tvm::AttrVisitor* v) {
    // `context_` is not visited
    // `rand_state_` is not visited
    // `state_` is not visited

    /*** Configuration: global ***/
    v->Visit("population_size", &population_size);
    v->Visit("num_empty_iters_before_early_stop", &num_empty_iters_before_early_stop);
    /*** Configuration: the initial population ***/
    v->Visit("init_measured_ratio", &init_measured_ratio);
    v->Visit("init_min_unmeasured", &init_min_unmeasured);
    v->Visit("max_fail_count", &max_fail_count);
    /*** Configuration: evolution ***/
    v->Visit("genetic_num_iters", &genetic_num_iters);
    v->Visit("genetic_mutate_prob", &genetic_mutate_prob);
    v->Visit("genetic_max_fail_count", &genetic_max_fail_count);
    /*** Configuration: pick states for measurement ***/
    v->Visit("eps_greedy", &eps_greedy);
  }

  static constexpr const char* _type_key = "meta_schedule.EvolutionarySearch";
  TVM_DECLARE_FINAL_OBJECT_INFO(EvolutionarySearchNode, SearchStrategyNode);

  void InitializeWithTuneContext(const TuneContext& ctx) final {
    // LOG(INFO) << "InitializeWithTuneContext";
    // LOG(INFO) << "ctx->num_threads=" << ctx->num_threads;
    CHECK(ctx->num_threads > 0) << "ValueError: `TuneContext.num_threads` must be > 0";
    CHECK(ctx->space_generator.defined())
        << "ValueError: `TuneContext.space_generator` must be defined";
    CHECK(ctx->space_generator.value()->postprocs.defined())
        << "ValueError: `TuneContext.space_generator.postprocs` must be defined";
    CHECK(ctx->space_generator.value()->mutator_probs.defined())
        << "ValueError: `TuneContext.space_generator.mutator_probs` must be defined";
    this->ctx_ = ctx.get();
    this->postprocs_ = ctx->space_generator.value()->postprocs.value();
    // Object-keyed maps need not have a reproducible iteration order. Build the
    // sampling intervals once in descending mass order, before consuming RNG.
    // Equal masses of the same type keep their relative order (e.g. PyMutators).
    mutator_probs_.clear();
    for (const auto& kv : ctx->space_generator.value()->mutator_probs.value()) {
      CHECK(std::isfinite(kv.second->value) && kv.second->value >= 0)
          << "ValueError: expected a finite nonnegative mutator weight";
      mutator_probs_.push_back(kv);
    }
    std::stable_sort(mutator_probs_.begin(), mutator_probs_.end(),
                     [](const auto& a, const auto& b) {
                       if (a.second->value != b.second->value) {
                         return a.second->value > b.second->value;
                       }
                       return a.first->GetTypeKey() < b.first->GetTypeKey();
                     });
    this->rand_state_ = ForkSeed(&ctx->rand_state);
    this->state_.reset();
  }

  void PreTuning(int max_trials, int num_trials_per_iter, const Array<Schedule>& design_spaces,
                 const Optional<Database>& database, const Optional<CostModel>& cost_model) final {
    // LOG(INFO) << "PreTuning";
    // LOG(INFO) << "max_trials=" << max_trials;
    // LOG(INFO) << "num_trials_per_iter=" << num_trials_per_iter;
    // LOG(INFO) << "design_spaces.size()=" << design_spaces.size();
    // LOG(INFO) << "database=" << database;
    // LOG(INFO) << "cost_model=" << cost_model;
    // LOG(INFO) << "max_trials=" << max_trials;
    // LOG(INFO) << "this->ctx_=" << this->ctx_;
    // LOG(INFO) << "this->state_=" << (uintptr_t)this->state_;
    ICHECK(!design_spaces.empty());
    CHECK(this->ctx_ != nullptr) << "ValueError: Did you forget to initialize the TuneContext?";
    CHECK(database.defined())
        << "ValueError: Database is not supplied in PreTuning. Evolutionary"
           "search algorithm requires a database to be present, so that it "
           "could sample from previously-explored population. If you do not "
           "intent to store data on disk, please use `tvm.meta_schedule.database.MemoryDatabase`";
    CHECK(cost_model.defined())
        << "ValueError: CostModel is not supplied in PreTuning. Evolutionary search "
           "algorithm expects a cost model to filter out potentially less efficient kernels. If "
           "you do not expect a cost model to help, please use "
           "`tvm.meta_schedule.cost_model.RandomModel`";
    CHECK(this->state_ == nullptr)
        << "ValueError: `PreTuning` is already invoked without corresponding `PostTuning`.";
    this->state_ = std::make_unique<State>(this, max_trials, num_trials_per_iter, design_spaces,
                                           database.value(), cost_model.value());
  }

  void MaskDesignSpaces(const Array<Integer>& design_spaces_mask) final {
    // LOG(INFO) << "MaskDesignSpaces";
    CHECK(this->state_ != nullptr)
        << "ValueError: `PreTuning` has to be called once fore using `MaskDesignSpaces`.";
    // LOG(INFO) << "this->state_->design_spaces.size()=" << this->state_->design_spaces.size();
    // LOG(INFO) << "design_spaces_mask.size()=" << design_spaces_mask.size();
    // LOG(INFO) << "this->state_->design_spaces_mask.size()=" << this->state_->design_spaces_mask.size();
    CHECK(this->state_->design_spaces.size() == design_spaces_mask.size())
        << "Size missmatch";
    CHECK(this->state_->design_spaces_mask.size() == design_spaces_mask.size())
        << "Size missmatch";
    this->state_->design_spaces_mask = design_spaces_mask;
  }

  void PostTuning() final {
    CHECK(this->state_ != nullptr) << "ValueError: `PostTuning` is invoked without corresponding "
                                      "`PreTuning`, or `PostTuning` is already invoked.";
    this->state_.reset();
  }

  Optional<Array<MeasureCandidate>> GenerateMeasureCandidates() final {
    // LOG(INFO) << "GenerateMeasureCandidates";
    ICHECK(this->state_ != nullptr);
    return this->state_->GenerateMeasureCandidates();
  }

  void NotifyRunnerResults(const Array<MeasureCandidate>& measure_candidates,
                           const Array<RunnerResult>& results) final {
    ICHECK(this->state_ != nullptr);
    this->state_->NotifyRunnerResults(measure_candidates, results);
  }

  SearchStrategy Clone() const final {
    ObjectPtr<EvolutionarySearchNode> n = make_object<EvolutionarySearchNode>();
    n->population_size = this->population_size;
    n->num_empty_iters_before_early_stop = this->num_empty_iters_before_early_stop;
    n->init_measured_ratio = this->init_measured_ratio;
    n->init_min_unmeasured = this->init_min_unmeasured;
    n->max_fail_count = this->max_fail_count;
    n->genetic_num_iters = this->genetic_num_iters;
    n->genetic_mutate_prob = this->genetic_mutate_prob;
    n->genetic_max_fail_count = this->genetic_max_fail_count;
    n->eps_greedy = this->eps_greedy;
    n->ctx_ = this->ctx_;
    n->rand_state_ = this->rand_state_;
    n->state_ = nullptr;  // cleared the state
    return SearchStrategy(n);
  }
};

// std::vector<std::pair<Schedule, int>> EvolutionarySearchNode::State::PickBestFromDatabase(int num) {
//   auto _ = Profiler::TimedScope("EvoSearch/PickBestFromDatabase");
//   // TODO: alternatively get random?
//   std::vector<tir::Trace> measured_traces;
//   measured_traces.reserve(num);
//   Array<TuningRecord> top_records = this->database_->GetTopK(this->token_, num);
//   for (TuningRecord record : top_records) {
//     measured_traces.push_back(record->trace);
//   }
//   int actual_num = measured_traces.size();
//   ThreadedTraceApply pp(self->postprocs_);
//   std::vector<std::pair<Schedule, int>> results(actual_num, std::pair<Schedule, int>{Schedule{nullptr}, -1});
//   auto f_proc_measured = [this, &measured_traces, &results, &pp](int thread_id,
//                                                                  int trace_id) -> void {
//     PerThreadData& data = this->per_thread_data_.at(thread_id);
//     TRandState* rand_state = &data.rand_state;
//     const IRModule& mod = data.mod;
//     tir::Trace trace = measured_traces.at(trace_id);
//     std::pair<Schedule, int>& result = results.at(trace_id);
//     ICHECK(!result.first.defined());
//     if (Optional<Schedule> sch = pp.Apply(mod, trace, rand_state)) {
//       result.first = sch.value();
//       result.second = space_idx;
//     } else {
//       LOG(FATAL) << "ValueError: Cannot postprocess the trace:\n" << trace;
//       throw;
//     }
//   };
//   support::parallel_for_dynamic(0, actual_num, self->ctx_->num_threads, f_proc_measured);
//   return results;
// }
std::vector<std::pair<Schedule, int>>
EvolutionarySearchNode::State::PickBestFromDatabase(int num) {
  auto _ = Profiler::TimedScope("EvoSearch/PickBestFromDatabase");

  struct MeasuredTrace {
    tir::Trace trace;
    int space_idx;
  };

  std::vector<MeasuredTrace> measured_traces;
  measured_traces.reserve(num);

  Array<TuningRecord> top_records =
      this->database_->GetTopK(this->token_, num);

  for (const TuningRecord& record : top_records) {
    // LOG(INFO) << "record->space_idx=" << record->space_idx;
    measured_traces.push_back(
        MeasuredTrace{
            record->trace,
            record->space_idx,
        });
  }

  int actual_num =
      static_cast<int>(measured_traces.size());

  ThreadedTraceApply pp(self->postprocs_);

  std::vector<std::pair<Schedule, int>> results(
      actual_num,
      std::pair<Schedule, int>{
          Schedule{nullptr},
          -1,
      });

  auto f_proc_measured =
      [this, &measured_traces, &results, &pp](
          int thread_id,
          int trace_id) -> void {
        PerThreadData& data =
            this->per_thread_data_.at(thread_id);

        TRandState* rand_state =
            &data.rand_state;

        const IRModule& mod =
            data.mod;

        const MeasuredTrace& measured =
            measured_traces.at(trace_id);

        tir::Trace trace =
            measured.trace;

        int space_idx =
            measured.space_idx;

        std::pair<Schedule, int>& result =
            results.at(trace_id);

        ICHECK(!result.first.defined());

        if (Optional<Schedule> sch =
                pp.Apply(
                    mod,
                    trace,
                    rand_state)) {
          result.first = sch.value();
          result.second = space_idx;
        } else {
          LOG(FATAL)
              << "ValueError: Cannot postprocess "
                 "the trace:\n"
              << trace;
          throw;
        }
      };

  support::parallel_for_dynamic(
      0,
      actual_num,
      self->ctx_->num_threads,
      f_proc_measured);

  return results;
}

std::vector<std::pair<Schedule, int>> EvolutionarySearchNode::State::SampleInitPopulation(int num) {
  auto _ = Profiler::TimedScope("EvoSearch/SampleInitPopulation");
  ThreadedTraceApply pp(self->postprocs_);
  std::vector<std::pair<Schedule, int>> out_schs;
  std::vector<int> enabled_design_space_idxs;
  // Array<Integer> design_spaces_mask;
  int num_enabled = 0;
  CHECK(design_spaces_mask.size() == design_spaces.size()) << "Size missmatch";
  for (size_t i = 0; i < design_spaces_mask.size(); i++) {
    int enabled = design_spaces_mask[i]->value;
    // LOG(INFO) << "i,enabled=" << i << "," << enabled;
    if (enabled) {
      enabled_design_space_idxs.push_back(static_cast<int>(i));
      num_enabled++;
    }
  }
  LOG(INFO) << "num_enabled=" << num_enabled;
  CHECK(num_enabled > 0) << "ValueError: all design_spaces are masked";
  int fail_count = 0;
  bool auto_num = false;
  if (num < 0) {
      // auto num mode
      auto_num = true;
      // self->ctx_->num_threads
      // num = 128;
      num = 512;
  }
  // std::unordered_map<std::string, int> decision_counts;
  // std::mutex decision_counts_mutex;
  IRModuleSet exists(database_->GetModuleEquality());
  exists = this->measured_workloads_;
  // while (static_cast<int>(out_schs.size()) < (auto_num ? 1000000 : self->init_min_unmeasured) &&
  while (static_cast<int>(out_schs.size()) < (auto_num ? 100000 : self->init_min_unmeasured) &&
         fail_count < self->max_fail_count) {
    // LOG(INFO) << "while";
    std::vector<std::pair<Schedule, int>> results(num, std::pair<Schedule, int>{nullptr, -1});
    // auto f_proc_unmeasured = [this, &results, &pp, &decision_counts, &decision_counts_mutex](int thread_id, int trace_id) -> void {
    auto f_proc_unmeasured = [this, &results, &pp, &enabled_design_space_idxs](int thread_id, int trace_id) -> void {
      PerThreadData& data = this->per_thread_data_.at(thread_id);
      TRandState* rand_state = &data.rand_state;
      const IRModule& mod = data.mod;
      std::pair<Schedule, int>& result = results.at(trace_id);
      ICHECK(!result.first.defined());
      bool use_pool = this->pool_.size();
      if (use_pool) {
          // LOG(INFO) << "use_pool=" << use_pool;
          int pool_index = tir::SampleInt(rand_state, 0, this->pool_.size());
          // LOG(INFO) << "pool_index=" << pool_index;
          std::pair<Schedule, int> temp = this->pool_[pool_index];
          result.first = temp.first;
          result.second = temp.second;
          // LOG(INFO) << "result.second=" << result.second;
      } else {
          int enabled_design_space_index = tir::SampleInt(rand_state, 0, enabled_design_space_idxs.size());
          // LOG(INFO) << "enabled_design_space_index=" << enabled_design_space_index;
          int design_space_index = enabled_design_space_idxs[enabled_design_space_index];
          // LOG(INFO) << "design_space_index=" << design_space_index;
          // auto t0 = std::chrono::high_resolution_clock::now();
          tir::Trace trace(design_spaces[design_space_index]->insts, {});
          // auto t1 = std::chrono::high_resolution_clock::now();
          if (Optional<Schedule> sch = pp.Apply(mod, trace, rand_state)) {
            result.first = sch.value();
            result.second = design_space_index;
          }
      }
      // auto t2 = std::chrono::high_resolution_clock::now();
      // std::string design_space_str = meta_schedule::JSONDumps(design_spaces[design_space_index]->AsJSON(false));
      // std::string trace_str = meta_schedule::JSONDumps(trace->AsJSON(false));
      // if (sch.defined()) {
      // if (result.defined()) {
      // std::string sch_trace_str = meta_schedule::JSONDumps(sch.value()->trace()->AsJSON(false));
      // Optional<tir::Trace> sch_trace = result->trace();
      // std::string sch_trace_str = "";
      // std::string sch_trace_decisions_str = "";
      // std::string key = "";

      // if (sch_trace.defined()) {
      //   ObjectRef trace_json = sch_trace.value()->AsJSON(false);
      //   sch_trace_str = meta_schedule::JSONDumps(trace_json);
      //   if (const auto* arr = trace_json.as<runtime::ArrayNode>()) {
      //     // LOG(INFO) << "is arr";
      //     ObjectRef decisions = arr->at(1);
      //     sch_trace_decisions_str = meta_schedule::JSONDumps(decisions);
      //     key = std::to_string(design_space_index) + ":" + sch_trace_decisions_str;
      //     // LOG(INFO) << "key=" << key;
      //     {
      //       std::lock_guard<std::mutex> lock(decision_counts_mutex);
      //       decision_counts[key]++;
      //       if (decision_counts[key] > 1) {
      //         // LOG(INFO) << "Duplicate decisions! count=" << decision_counts[key];
      //       }
      //     }
      //   }
      // }
      // }
      // auto t3 = std::chrono::high_resolution_clock::now();
      // LOG(INFO) << "design_space_str=" << design_space_str;
      // LOG(INFO) << "trace_str=" << trace_str;
      // LOG(INFO) << "sch_trace_str=" << sch_trace_str;
      // LOG(INFO) << "sch_trace_decisions_str=" << sch_trace_decisions_str;
      // LOG(INFO) << "key=" << key;
      // double trace_ms = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
      // double apply_ms = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count() / 1000.0;
      // double json_ms = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count() / 1000.0;
      // LOG(INFO) << "Trace took " << trace_ms << " ms";
      // LOG(INFO) << "pp.Apply took " << apply_ms << " ms";
      // LOG(INFO) << "AsJSON took " << json_ms << " ms";
    };
    support::parallel_for_dynamic(0, num, self->ctx_->num_threads, f_proc_unmeasured);
    // support::parallel_for_dynamic(0, num, 1, f_proc_unmeasured);
    bool found_new = false;
    int added = 0, skipped = 0;
    for (int i = 0; i < num; i++) {
      if (results[i].first.defined()) {
        if (auto_num) {
          std::pair<Schedule, int> sch = results[i];
          IRModule mod = sch.first->mod();
          // LOG(INFO) << "sch=" << sch;
          // LOG(INFO) << "mod=" << mod;
          size_t shash = ModuleHash(mod);
          // LOG(INFO) << "shash=" << shash;
          if (!exists.Has(mod, shash)) {
            added += 1;
            found_new = true;
            exists.Add(mod, shash);
            out_schs.push_back(results[i]);
          } else {
            skipped += 1;
          }
        } else {
          added += 1;
          found_new = true;
          out_schs.push_back(results[i]);
        }
      }
    }
    fail_count += !found_new;
    LOG(INFO) << "added/skipped=" << added << "/" << skipped;
    // LOG(INFO) << "fail_count=" << fail_count;
    // LOG(INFO) << "static_cast<int>(out_schs.size())=" << static_cast<int>(out_schs.size());
    // TVM_PY_LOG(INFO, self->ctx_->logger) << "Sample-Init-Population summary:\n"
    //                                      << pp.SummarizeFailures();
    // LOG(INFO) << "Sample-Init-Population summary:\n"
    //                                      << pp.SummarizeFailures();
    // int total = 0;
    // int unique = decision_counts.size();

    // for (const auto& kv : decision_counts) {
    //   total += kv.second;
    // }
    // LOG(INFO) << "total_samples=" << total;
    // LOG(INFO) << "unique_decisions=" << unique;
    // LOG(INFO) << "duplicates=" << (total - unique);
  }
  return out_schs;
}

std::vector<std::pair<Schedule, int>> EvolutionarySearchNode::State::EvolveWithCostModel(
    std::vector<std::pair<Schedule, int>> population, int num) {
  IRModuleSet exists(database_->GetModuleEquality());
  {
    auto _ = Profiler::TimedScope("EvoSearch/Evolve/Misc/CopyMeasuredWorkloads");
    ICHECK_GT(num, 0);
    // The heap to record best schedule, we do not consider schedules that are already measured
    exists = this->measured_workloads_;
    // LOG(INFO) << "exists.Size()=" << exists.Size();
  }
  SizedHeap heap(num);
  for (int iter = 0;; ++iter) {
    // Predict normalized score with the cost model,
    if (population.size() == 0) {
        std::vector<std::pair<Schedule, int>> results;
        return results;
    }
    std::vector<double> scores =
        PredictNormalizedScore(population, GetRef<TuneContext>(self->ctx_), this->cost_model_);

    {
      auto _ = Profiler::TimedScope("EvoSearch/Evolve/Misc");
      ICHECK_EQ(scores.size(), population.size());
      // LOG(INFO) << "population.size()=" << population.size();
      size_t num_added = 0, num_skipped = 0;
      for (int i = 0, n = population.size(); i < n; ++i) {
        Schedule sch = population.at(i).first;
        int space_idx = population.at(i).second;
        IRModule mod = sch->mod();
        size_t shash = ModuleHash(mod);
        double score = scores.at(i);
        if (!exists.Has(mod, shash)) {
          // LOG(INFO) << "not exists!";
          exists.Add(mod, shash);
          heap.Push(sch, score,space_idx);
          num_added++;
        } else {
          // LOG(INFO) << "skip existing shash=" << shash;
          num_skipped++;
        }
      }
      // LOG(INFO) << "heap.size=" << heap.Size();
      // LOG(INFO) << "num_added=" << num_added;
      // LOG(INFO) << "num_skipped=" << num_skipped;
      // Discontinue once it reaches end of search
      if (iter == self->genetic_num_iters) {
        break;
      }
      // Set threaded samplers, with probability from predicated normalized throughput
      for (PerThreadData& data : this->per_thread_data_) {
        data.Set(scores, self->genetic_mutate_prob, self->mutator_probs_);
      }
    }
    {
      // LOG(INFO) << "EvoSearch/Evolve/Mutation";
      if (self->population_size < 0) {
        // LOG(INFO) << "skip mutate";
      } else {
        auto _ = Profiler::TimedScope("EvoSearch/Evolve/Mutation");
        ThreadedTraceApply pp(self->postprocs_);
        ConcurrentBitmask cbmask(self->population_size);
        std::vector<std::pair<Schedule, int>> next_population(self->population_size, std::pair<Schedule, int>{nullptr, -1});
        // The worker function
        auto f_find_candidate = [&cbmask, &population, &next_population, &pp, this](int thread_id,
                                                                                    int trace_id) {
          // Prepare samplers
          PerThreadData& data = this->per_thread_data_.at(thread_id);
          TRandState* rand_state = &data.rand_state;
          const IRModule& mod = data.mod;
          std::function<int()>& trace_sampler = data.trace_sampler;
          std::function<Optional<Mutator>()>& mutator_sampler = data.mutator_sampler;
          std::pair<Schedule, int>& result = next_population.at(trace_id);
          int sampled_trace_id = -1;
          // Loop until success
          for (int fail_count = 0; fail_count <= self->genetic_max_fail_count; ++fail_count) {
            sampled_trace_id = trace_sampler();
            tir::Trace trace = population.at(sampled_trace_id).first->trace().value();
            int space_idx = population.at(sampled_trace_id).second;
            if (Optional<Mutator> opt_mutator = mutator_sampler()) {
              // Decision: mutate
              Mutator mutator = opt_mutator.value();
              if (Optional<tir::Trace> new_trace = mutator->Apply(trace, rand_state)) {
                if (Optional<Schedule> sch = pp.Apply(mod, new_trace.value(), rand_state)) {
                  // note that sch's trace is different from new_trace
                  // because it contains post-processing information
                  result.first = sch.value();
                  result.second = space_idx;
                  break;
                }
              }
            } else if (cbmask.QueryAndMark(sampled_trace_id)) {
              // Decision: do not mutate
              break;
            }
          }
          // if retry count exceeds the limit, reuse an old sample
          if (!result.first.defined()) {
            result = population.at(sampled_trace_id);
          }
        };
        support::parallel_for_dynamic(0, self->population_size, self->ctx_->num_threads,
                                      f_find_candidate);

        population.swap(next_population);
        TVM_PY_LOG(INFO, self->ctx_->logger) << "Evolve iter #" << iter << " done. Summary:\n"
                                                  << pp.SummarizeFailures();
        // LOG(INFO) << "Evolve iter #" << iter << " done. Summary:\n"
        //                                           << pp.SummarizeFailures();
      }
    }
  }
  // Return the best states from the heap, sorting from higher score to lower ones
  {
    auto _ = Profiler::TimedScope("EvoSearch/Evolve/Misc");
    std::sort(heap.heap.begin(), heap.heap.end());
    std::vector<std::pair<Schedule, int>> results;
    results.reserve(num);
    for (const SizedHeap::Item& item : heap.heap) {
      results.push_back({item.sch, item.space_idx});
    }

    constexpr int kNumScoresPerLine = 16;
    std::ostringstream os;
    int n = heap.heap.size();
    for (int st = 0; st < n; st += kNumScoresPerLine) {
      os << std::endl;
      int ed = std::min(st + kNumScoresPerLine, n);
      os << "[" << (st + 1) << " : " << ed << "]:\t";
      for (int i = st; i < ed; ++i) {
        if (i != st) {
          os << "  ";
        }
        os << std::fixed << std::setprecision(4) << heap.heap.at(i).score;
      }
    }
    TVM_PY_LOG(INFO, self->ctx_->logger)
        << "Scores of the best " << n << " candidates:" << os.str();
    return results;
  }
}

std::vector<std::pair<Schedule, int>> EvolutionarySearchNode::State::PickWithEpsGreedy(
    const std::vector<std::pair<Schedule, int>>& unmeasured, const std::vector<std::pair<Schedule, int>>& bests, int num) {
  auto _ = Profiler::TimedScope("EvoSearch/PickWithEpsGreedy");
  // LOG(INFO) << "PickWithEpsGreedy";
  // LOG(INFO) << "num=" << num;
  int num_rands = static_cast<int>(std::ceil(num * self->eps_greedy));
  if (self->eps_greedy > 0.0) {
    num_rands = std::max(1, num_rands);
  }
  num_rands = std::min(num_rands, num);
  // LOG(INFO) << "num_rands=" << num_rands;
  int num_bests = num - num_rands;
  // LOG(INFO) << "num_bests=" << num_bests;
  std::vector<int> rands =
      tir::SampleWithoutReplacement(&self->rand_state_, unmeasured.size(), unmeasured.size());
  std::vector<std::pair<Schedule, int>> results;
  results.reserve(num);
  IRModuleSet& measured_workloads = this->measured_workloads_;
  for (int i = 0, i_bests = 0, i_rands = 0; i < num; ++i) {
    // LOG(INFO) << "i=" << i;
    // LOG(INFO) << "i_bests=" << i_bests;
    // LOG(INFO) << "i_rands=" << i_rands;
    bool has_best = i_bests < static_cast<int>(bests.size());
    bool has_rand = i_rands < static_cast<int>(rands.size());
    // Pick a schedule
    Schedule sch{nullptr};
    int space_idx = -1;
    // If needs `bests`, then prefer `bests`
    if (i < num_bests) {
      // LOG(INFO) << "i < num_bests";
      if (has_best) {
        std::pair<Schedule, int> best = bests[i_bests++];
        sch = best.first;
        space_idx = best.second;
      } else if (has_rand) {
        std::pair<Schedule, int> rand = unmeasured[rands[i_rands++]];
        sch = rand.first;
        space_idx = rand.second;
      } else {
        // LOG(INFO) << "break1";
        break;
      }
    } else {
      // LOG(INFO) << "!(i < num_bests)";
      // Else prefer `rands`
      if (has_rand) {
        // LOG(INFO) << "pick rand";
        std::pair<Schedule, int> rand = unmeasured[rands[i_rands++]];
        sch = rand.first;
        space_idx = rand.second;
      } else if (has_best) {
        // LOG(INFO) << "pick best";
        std::pair<Schedule, int> best = bests[i_bests++];
        sch = best.first;
        space_idx = best.second;
      } else {
        // LOG(INFO) << "break2";
        break;
      }
    }
    IRModule mod = sch->mod();
    size_t shash = ModuleHash(mod);
    if (!measured_workloads.Has(mod, shash)) {
      // LOG(INFO) << "add workload shash=" << shash;
      measured_workloads.Add(mod, shash);
      results.push_back({sch, space_idx});
    }
  }
  // LOG(INFO) << "results.size()=" << results.size();
  return results;
}

Optional<Array<MeasureCandidate>> EvolutionarySearchNode::State::GenerateMeasureCandidates() {
  // LOG(INFO) << "State::GenerateMeasureCandidates";
  if (st >= max_trials) {
    LOG(INFO) << "st >= max_trials";
    return NullOpt;
  }
  int sample_num = num_trials_per_iter;
  if (ed > max_trials) {
    sample_num = max_trials - st;
    ed = max_trials;
  }
  ICHECK_LT(st, ed);
  int pop = self->population_size;
  // LOG(INFO) << "pop=" << pop;
  std::vector<std::pair<Schedule, int>> inits;

  TVM_PY_LOG(INFO, self->ctx_->logger) << "Generating candidates......";
  // LOG(INFO) << "Generating candidates......";
  std::vector<std::pair<Schedule, int>> measured;
  // LOG(INFO) << "pop=" << pop;
  if (pop >= 0) {
      inits.reserve(pop);
      measured = PickBestFromDatabase(pop * self->init_measured_ratio);
      TVM_PY_LOG(INFO, self->ctx_->logger)
          << "Picked top " << measured.size() << " candidate(s) from database";
      // LOG(INFO)
      //     << "Picked top " << measured.size() << " candidate(s) from database";
      inits.insert(inits.end(), measured.begin(), measured.end());
  }
  std::vector<std::pair<Schedule,int>> unmeasured = SampleInitPopulation(pop - measured.size());
  if ((static_cast<int>(unmeasured.size()) < self->init_min_unmeasured) && (pop >= 0)) {
    TVM_PY_LOG(WARNING, self->ctx_->logger)
        << "Cannot sample enough initial population, evolutionary search failed.";
    // LOG(INFO)
    //     << "Cannot sample enough initial population, evolutionary search failed.";
    return NullOpt;
  }
  TVM_PY_LOG(INFO, self->ctx_->logger) << "Sampled " << unmeasured.size() << " candidate(s)";
  // LOG(INFO) << "Sampled " << unmeasured.size() << " candidate(s)";
  inits.insert(inits.end(), unmeasured.begin(), unmeasured.end());
  // LOG(INFO) << "inits.size()=" << inits.size();
  std::vector<std::pair<Schedule, int>> bests = EvolveWithCostModel(inits, sample_num);
  // LOG(INFO) << "bests.size()=" << bests.size();
  TVM_PY_LOG(INFO, self->ctx_->logger)
      << "Got " << bests.size() << " candidate(s) with evolutionary search";
  std::vector<std::pair<Schedule, int>> picks = PickWithEpsGreedy(unmeasured, bests, sample_num);
  // LOG(INFO) << "picks.size()=" << picks.size();
  TVM_PY_LOG(INFO, self->ctx_->logger)
      << "Sending " << picks.size() << " candidates(s) for measurement";
  // LOG(INFO) << "empty=" << picks.empty();
  if (picks.empty()) {
    ++this->num_empty_iters;
    // LOG(INFO) << "this->num_empty_iters=" << this->num_empty_iters;
    if (this->num_empty_iters >= self->num_empty_iters_before_early_stop) {
      return NullOpt;
    }
  }
  return AssembleCandidates(picks);
}

void EvolutionarySearchNode::State::NotifyRunnerResults(
    const Array<MeasureCandidate>& measure_candidates, const Array<RunnerResult>& results) {
  st += results.size();
  ed += results.size();
}

size_t EvolutionarySearchNode::State::ModuleHash(const IRModule& mod) const {
  return database_->GetModuleEquality().Hash(mod);
}

SearchStrategy SearchStrategy::EvolutionarySearch(int population_size,         //
                                                  double init_measured_ratio,  //
                                                  int init_min_unmeasured,     //
                                                  int max_fail_count,          //
                                                  int genetic_num_iters,       //
                                                  double genetic_mutate_prob,  //
                                                  int genetic_max_fail_count,  //
                                                  double eps_greedy) {
  TVM_META_SCHEDULE_CHECK_PROB_RANGE(init_measured_ratio, "Initial measured ratio");
  TVM_META_SCHEDULE_CHECK_PROB_RANGE(genetic_mutate_prob, "Mutation probability");
  TVM_META_SCHEDULE_CHECK_PROB_RANGE(eps_greedy, "Greedy pick probability");
  ObjectPtr<EvolutionarySearchNode> n = make_object<EvolutionarySearchNode>();
  n->population_size = population_size;
  n->num_empty_iters_before_early_stop = 5;
  n->init_measured_ratio = init_measured_ratio;
  n->init_min_unmeasured = init_min_unmeasured;
  n->max_fail_count = max_fail_count;
  n->genetic_num_iters = genetic_num_iters;
  n->genetic_max_fail_count = genetic_max_fail_count;
  n->genetic_mutate_prob = genetic_mutate_prob;
  n->eps_greedy = eps_greedy;
  return SearchStrategy(n);
}

class EvolutionarySearch : public SearchStrategy {
 public:
  TVM_DEFINE_MUTABLE_NOTNULLABLE_OBJECT_REF_METHODS(EvolutionarySearch, SearchStrategy,
                                                    EvolutionarySearchNode);
};

Array<Schedule> EvolutionarySearchSampleInitPopulation(EvolutionarySearch self, int num) {
  // TODO: expose space_idxs?
  // std::vector<Schedule> results = self->state_->SampleInitPopulation(num);
  // return Array<Schedule>(results.begin(), results.end());
  std::vector<std::pair<Schedule, int>> results = self->state_->SampleInitPopulation(num);
  Array<Schedule> results2;
  for (std::pair<Schedule, int> temp : results) {
      Schedule sch = temp.first;
      results2.push_back(sch);
  }
  return results2;
}

void EvolutionarySearchUpdatePopulationSize(EvolutionarySearch self, int population_size) {
  self->population_size = population_size;
}

// void EvolutionarySearchUpdatePool(EvolutionarySearch self, std::vector<std::pair<Schedule, int>> pool) {
//   CHECK(self->state_ != nullptr);
//   self->state_->pool_ = pool;
// }
void EvolutionarySearchUpdatePool(EvolutionarySearch self,
                                  Array<Schedule> schedules,
                                  Array<Integer> indices) {
  CHECK(self->state_ != nullptr);
  CHECK(indices.empty() || schedules.size() == indices.size())
      << "indices must either be empty or have the same length as schedules";


  std::vector<std::pair<Schedule, int>> pool;
  pool.reserve(schedules.size());

  for (size_t i = 0; i < schedules.size(); ++i) {
    int idx = indices.empty() ? -1 : indices[i].IntValue();
    pool.emplace_back(schedules[i], idx);
  }

  self->state_->pool_ = std::move(pool);
}

Array<Schedule> EvolutionarySearchEvolveWithCostModel(EvolutionarySearch self,
                                                      Array<Schedule> population, int num) {
  // TODO: expose space_idxs?
  Array<Schedule> result;
  // std::vector<Schedule> population_vec =
  //     std::vector<Schedule>(population.begin(), population.end());
  std::vector<std::pair<Schedule, int>> population_vec;
  population_vec.reserve(population.size());
  for (Schedule sch : population) {
      population_vec.push_back({sch, -1});
  }
  std::vector<std::pair<Schedule, int>> schs = self->state_->EvolveWithCostModel(population_vec, num);
  for (std::pair<Schedule, int> temp : schs) {
    Schedule sch = temp.first;
    IRModule mod = sch->mod();
    size_t shash = self->state_->ModuleHash(mod);
    if (!self->state_->measured_workloads_.Has(mod, shash)) {
      self->state_->measured_workloads_.Add(mod, shash);
      result.push_back(sch);
    }
  }
  return result;
}

TVM_REGISTER_NODE_TYPE(EvolutionarySearchNode);
TVM_REGISTER_GLOBAL("meta_schedule.SearchStrategyEvolutionarySearchMutatorOrder")
    .set_body_typed([](EvolutionarySearch self) {
      Array<Mutator> order;
      for (const auto& kv : self->mutator_probs_) {
        order.push_back(kv.first);
      }
      return order;
    });
TVM_REGISTER_GLOBAL("meta_schedule.SearchStrategyEvolutionarySearch")
    .set_body_typed(SearchStrategy::EvolutionarySearch);
TVM_REGISTER_GLOBAL("meta_schedule.SearchStrategyEvolutionarySearchSampleInitPopulation")
    .set_body_typed(EvolutionarySearchSampleInitPopulation);
TVM_REGISTER_GLOBAL("meta_schedule.SearchStrategyEvolutionarySearchUpdatePopulationSize")
    .set_body_typed(EvolutionarySearchUpdatePopulationSize);
TVM_REGISTER_GLOBAL("meta_schedule.SearchStrategyEvolutionarySearchUpdatePool")
    .set_body_typed(EvolutionarySearchUpdatePool);
TVM_REGISTER_GLOBAL("meta_schedule.SearchStrategyEvolutionarySearchEvolveWithCostModel")
    .set_body_typed(EvolutionarySearchEvolveWithCostModel);

}  // namespace meta_schedule
}  // namespace tvm
