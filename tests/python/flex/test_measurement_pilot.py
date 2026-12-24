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

"""Bind numerical cases, partitions and the published scheduled TIR before any run."""

from dataclasses import replace
import numpy as np
import pytest

from tvm.flex.dispatch.measurement import pilot, protocol as p
from tvm.flex.dispatch.validation import adapter
from measurement_fixtures import fixture, domain, prepared


@pytest.mark.parametrize("backend", p.BACKENDS)
def test_queue_commitments_across_partitions(tmp_path, backend):
    root = fixture(tmp_path / "inputs")
    a, b = (pilot.prepare(root, domain(), backend, m) for m in p.PARTITIONS)
    assert a.planner.plan.id != b.planner.plan.id
    assert a.contract.key != b.contract.key
    assert len(a.planner.spaces.contexts) == 10 and len(b.planner.spaces.contexts) == 8
    assert a.rows == b.rows and len(a.rows) == 20
    assert a.base.study.snapshot.protocol.startswith("measured-v1.")
    assert len(a.cases) == 10 and len(a.controls) == 6
    assert len(a.model.outputs) == 4
    for i, proposal in enumerate(a.planner.plan.initial):
        candidate = a.planner.candidates[proposal.id]
        case = a.cases[candidate.task]
        typ = a.rows[i][0].split(".")[1]
        assert [imp.id for imp in adapter.imports(a, candidate)] == (
            [] if typ == "scalar" else [typ]
        )
        assert case.inputs[1].nbytes == 32
        assert np.array_equal(a.model.outputs[int(a.rows[i][0][4])], case.outputs[0])
    rows = list(a.rows)
    rows[2], rows[3] = rows[3], rows[2]
    with pytest.raises(ValueError, match="queue"):
        pilot.check_rows(backend, rows)
    with pytest.raises(ValueError, match="queue"):
        pilot.prepare(root, replace(domain(), queue="0" * 64), backend, "union")


def test_inputs_are_bound_and_immutable(prepared):
    task = next(iter(prepared.cases))
    with pytest.raises(ValueError):
        prepared.cases[task].inputs[0][0, 0] = 31
    assert (
        prepared.contract.key != replace(prepared.contract, condition="measured-v1." + "c" * 64).key
    )
    with pytest.raises(ValueError, match="measured"):
        replace(prepared.contract, condition="synthetic-v1")
