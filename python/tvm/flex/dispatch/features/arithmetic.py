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

"""Default PerStoreFeature on the arithmetic view of a deployed dense schedule."""

from tvm import tir
from tvm.meta_schedule.feature_extractor import PerStoreFeature, PyFeatureExtractor
from tvm.meta_schedule.search_strategy import MeasureCandidate
from tvm.meta_schedule.utils import derived_object


def _arithmetic(context, candidate):
    """Keep the applied schedule, stopping just before the first opaque call.

    All tiling, ordering, worker splitting, cache placement and unrolling are
    complete by this point. Only tensorization and leaf import can follow.
    This is a feature view. It must never enter a builder or a database.
    """
    trace = candidate.sch.trace
    before = []
    for inst in trace.insts:
        if inst.kind.name == "Tensorize":
            break
        before.append(inst)
    else:
        raise ValueError("expected a tensorized measurement candidate")
    sch = tir.Schedule(context.mod, seed=1)
    tir.schedule.Trace(before, trace.decisions).apply_to_schedule(sch, remove_postproc=False)
    return MeasureCandidate(sch, candidate.args_info)


@derived_object
class ArithmeticStores(PyFeatureExtractor):
    """Leave feature definitions and XGB untouched. Count actual requests."""

    def __init__(self, tensorized):
        self.tensorized = tensorized
        self.base = PerStoreFeature()
        self.requests = 0

    def __str__(self):
        return "PerStoreFeature(before_tensorize)" if self.tensorized else "PerStoreFeature"

    def extract_from(self, context, candidates):
        views = [_arithmetic(context, c) for c in candidates] if self.tensorized else candidates
        rows = self.base.extract_from(context, views)
        if len(rows) != len(candidates) or any(m.shape[0] == 0 for m in rows):
            raise ValueError("opaque or missing arithmetic in deployed dense feature view")
        self.requests += len(rows)
        return list(rows)
