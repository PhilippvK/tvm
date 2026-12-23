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

"""MetaSchedule adapter that retains the native extractor for ordinary stores."""

import numpy as np
import tvm
from tvm import tir
from tvm.flex.target import resolve
from tvm.meta_schedule.feature_extractor import PerStoreFeature, PyFeatureExtractor
from tvm.meta_schedule.search_strategy import MeasureCandidate
from tvm.meta_schedule.utils import derived_object
from .schema import initialization, schema_for, values
from .sites import analyze


def _residual(candidate, func):
    mod = candidate.sch.mod
    copy = tvm.IRModule(dict(mod.functions), attrs=mod.attrs)
    copy.update_func(copy.get_global_var("main"), func)
    return MeasureCandidate(tir.Schedule(copy), candidate.args_info)


def _augment(rows, analysis, schema, state):
    operations, inits = analysis.sites, analysis.initializations
    if rows.ndim != 2 or rows.shape[1] != schema.base_width:
        raise ValueError("incompatible native feature width")
    matrix = np.zeros((len(rows) + len(inits) + len(operations), schema.width), dtype=rows.dtype)
    matrix[: len(rows), : schema.base_width] = rows
    for index, item in enumerate(inits, len(rows)):
        matrix[index, schema.base_width :] = initialization(schema.mode, item)
    for index, site in enumerate(operations, len(rows) + len(inits)):
        matrix[index, schema.base_width :] = values(schema.mode, site, state, len(operations))
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite site or store feature")
    return matrix


def _native(base, context, candidates):
    if not candidates:
        return []
    matrices = base.extract_from(context, candidates)
    if len(matrices) != len(candidates) or any(
        len(m.shape) != 2 or m.shape[1] != base.feature_vector_length for m in matrices
    ):
        raise ValueError("unexpected native feature count or width")
    return list(matrices)


def batch(base, context, candidates, schemas, traces=None):
    """Share one analysis and at most two native passes across all ablations."""
    state = resolve(context.target)
    samples, analyses = [], []
    if traces is None:
        traces = (None,) * len(candidates)
    for candidate, trace in zip(candidates, traces, strict=True):
        analysis, func = analyze(candidate.sch, state, trace=trace)
        samples.append(
            _residual(candidate, func)
            if any(s.passing == "value" for s in analysis.sites)
            else candidate
        )
        analyses.append(analysis)
    result = {}
    if any(s.mode == "stock" for s in schemas):
        result["stock"] = [x.numpy() for x in _native(base, context, candidates)]
    if any(s.mode != "stock" for s in schemas):
        native = [x.numpy() for x in _native(base, context, samples)]
        for schema in schemas:
            if schema.mode != "stock":
                result[schema.mode] = [
                    _augment(x, a, schema, state) for x, a in zip(native, analyses)
                ]
    return analyses, result


@derived_object
class _Extractor(PyFeatureExtractor):
    def __init__(self, mode):
        self.base = PerStoreFeature()
        self.schema = schema_for(mode, int(self.base.feature_vector_length))

    def extract_from(self, context, candidates):
        if self.schema.mode == "stock":
            return _native(self.base, context, candidates)
        _, result = batch(self.base, context, candidates, (self.schema,))
        return [tvm.nd.array(x) for x in result[self.schema.mode]]


def extractor(mode="kernel"):
    """Build a PyFeatureExtractor. All augmented modes use identical row ownership and width."""
    return _Extractor(mode)
