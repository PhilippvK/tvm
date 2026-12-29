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

"""Only an explicitly verified deployment enters the remote ask/tell API."""

import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.tuning.llvm import Native
from tvm.flex.dispatch.tuning.evolution import BATCH
from test_deployed_dense import make, tasks
from test_native_mlt import update


def test_reject_fixed_and_undeployed(tmp_path):
    with pytest.raises(ValueError):
        Native.deployed(update(tmp_path), "bad", seed=1, budget=64)
    ex = make(tmp_path)
    for task in ex.study.tasks:
        if task.id not in ex.search_tasks:
            with pytest.raises(ValueError):
                Native.deployed(ex, task.id, seed=1, budget=64)


def test_native_evolution_feedback(tmp_path):
    ex = make(tmp_path)
    for t in tasks(ex):
        with Native.deployed(ex, t.id, seed=13, budget=16) as search:
            assert isinstance(search.model, ms.cost_model.XGBModel)
            assert not search.learned
            candidates = search.ask()
            assert 0 < len(candidates) <= BATCH
            raw = ms.feature_extractor.PerStoreFeature()
            matrices = search.model.extractor.extract_from(search.ctx, list(candidates))
            assert all(a.shape[0] > 0 and a.shape[1] == raw.feature_vector_length for a in matrices)
            if t.kernel:
                # The stock extractor discards an opaque product with no arithmetic stores.
                assert all(a.shape[0] == 0 for a in raw.extract_from(search.ctx, list(candidates)))
            assert search.scored == 0
            with pytest.raises(ValueError):
                search.ask()
            for i, c in enumerate(candidates):
                try:
                    fc.build_dense_candidate(ex, t.id, c.sch)
                except (ValueError, tvm.error.TVMError):
                    continue
                break
            else:
                pytest.fail(f"no reproducible candidates in {t.id}")
            # Unit-test feedback only, never persisted to an experimental database.
            search.tell({i: [0.002, 0.001]})
            assert search.trained == 1 and not search.learned
            assert len(search.db) == 1
            assert search.db.get_all_tuning_records()[0].trace.as_json() == c.sch.trace.as_json()


def test_share_ranker_only_within_one_deployed_cell(tmp_path):
    ex = make(tmp_path)

    def panel(t):
        return t.kernel and ex.assessment.resolution.profile.catalog.get(t.kernel.id).is_panel

    same = [t.id for t in tasks(ex) if panel(t) and t.execution.family == "rvv"]
    assert len(same) == 2
    for other in tasks(ex):
        if other.id not in same:
            with pytest.raises(ValueError):
                with Native.deployed_group(ex, [*same, other.id], seed=13, budget=100):
                    pytest.fail("different search controls must not exchange feedback")
    with Native.deployed_group(ex, same, seed=13, budget=100) as streams:
        a, b = [streams[t] for t in same]
        assert a.model is b.model
        assert not tvm.ir.structural_equal(a.ctx.mod, b.ctx.mod)
        assert not a.db.same_as(b.db)
        for i, s in enumerate((a, b), 1):
            assert s.ask()
            s.tell({0: [0.001]})
            assert a.trained == b.trained == i
        assert len(a.db) == len(b.db) == 1
