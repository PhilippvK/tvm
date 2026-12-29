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
