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

"""Compile the two reference policies independently of measured history."""

from dataclasses import replace

import numpy as np
import pytest
import tvm

from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.measurement import native
from tvm.flex.dispatch.validation import Case
from compiler_fixtures import extract
from dispatch_fixtures import CPU
from planning_fixtures import three
from validation_fixtures import dense_data


@pytest.mark.parametrize("backend", ["c", "llvm"])
def test_control_graph_and_actual_standalone_symbols(tmp_path, backend):
    base = extract(three(), target=CPU.replace("llvm", backend))
    inputs, expected, _ = dense_data(base, multiple=True)
    lib = tmp_path / "loop.so"
    native.compile_bridge(lib)
    bridge = native.Bridge(lib)
    for label, build in (("default", fc.build_default), ("trivial", fc.build_trivial)):
        with tvm.meta_schedule.database.MemoryDatabase() as db:
            factory = build(base)
            assert len(db) == 0
        path = tmp_path / f"{label}.so"
        factory.export_library(str(path), cc="gcc", options=["-O3"])
        runner = native.graph(
            bridge,
            path,
            Case(tuple(inputs.values()), expected),
            tuple(inputs),
            factory.get_graph_json(),
        )
        runner.check()
        assert runner.batch.aliases == (0, 1, 2, 0)
        calls = factory.flex_manifest.invocations
        assert [x.variant for x in calls] == [f"call{i}.{label}" for i in range(3)]
        assert all(x.record is None for x in calls)
        module = tvm.runtime.load_module(str(path))
        task_lookup = {t.id: t for t in base.study.tasks}
        for i, call in enumerate(calls):
            task = task_lookup[call.task]
            assert task.schedule == ("fixed" if label == "default" else "identity")
            w = np.arange(32, dtype="int8").reshape(4, 8) + (0, 1, -18)[i]
            if task.packing:
                from tvm.flex.intrin.packing import pack_weight

                w = pack_weight(w, base.assessment.resolution.profile.catalog.get(task.kernel.id))
            case = Case((inputs["x"], w), (expected[i],))
            f = module.get_function(call.symbol, query_imports=True)
            bridge.bind(f, native.Batch(case, 1)).check()


def test_trivial_requires_a_complete_identity_control():
    base = extract(three())
    variants = tuple(
        replace(v, blocked=("fixture",)) if v.control == "trivial" else v
        for v in base.study.variants
    )
    with pytest.raises(ValueError, match="trivial"):
        fc.build_trivial(replace(base, study=replace(base.study, variants=variants)))
