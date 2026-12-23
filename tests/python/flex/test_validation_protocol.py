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

"""Protocol and inputs are part of the study, not tuning labels."""

from dataclasses import replace
import json
import numpy as np
import pytest
import tvm

from tvm.flex.dispatch import validation as v
from compiler_fixtures import CPU, extract, one_dense
from validation_fixtures import dense_data, study, SERIAL


def test_freeze_source_kernel_target_inputs_and_protocol():
    spec = study(target=CPU, multiple=True)
    contract = spec.contract
    assert contract == v.Contract.from_json(contract.to_json())
    assert contract.namespace == "synthetic"
    assert contract.snapshot.compiler == tvm.support.libinfo()["GIT_COMMIT_HASH"]
    assert contract.snapshot.toolchain == "host-test-v1"
    assert contract.protocol.workers == 1
    assert (
        contract.protocol.timer_resolution_ns is None and contract.protocol.verified_workers is None
    )
    assert contract.executor["name"] == "graph" and contract.runtime["name"] == "cpp"
    assert set(contract.inputs) == {"x", "w"} and len(contract.outputs) == 4
    assert len(contract.cases) == len(spec.planner.extraction.search_tasks) == 8
    assert {k.id for k in contract.kernels} == {"i8_dot4", "i8_multi4"}
    assert all(k.revision >= 1 and k.integrity for k in contract.kernels)
    assert contract.target == str(spec.planner.extraction.target)
    assert spec.planner.extraction.study.snapshot.protocol == contract.key
    assert contract.key.startswith("synthetic.")
    assert spec.model().spec.protocol == contract.key
    assert study(target=CPU, multiple=True).contract == contract


def test_compatibility_keys_change_in_lockstep():
    spec = study()
    p = spec.contract.protocol
    alternatives = [
        study(protocol=replace(p, **change))
        for change in (
            {"repeats": 3},
            {"number": 3},
            {"timer_resolution_ns": 10},
            {"flags": ("-O1",)},
            {"rtol": 1e-4},
            {"max_polls": 11},
            {"max_workspace_bytes": 4096},
            {"atol": 1e-7},
        )
    ] + [
        study(offset=2),
        study(target="c -device=flex_cpu -profile=host_scalar"),
        study(toolchain="second"),
    ]
    for other in alternatives:
        assert spec.contract.key != other.contract.key
        assert spec.planner.plan.id != other.planner.plan.id
        assert spec.model().spec.protocol != other.model().spec.protocol


@pytest.mark.parametrize(
    "change",
    [
        {"workers": 2},
        {"verified_workers": 2},
        {"repeats": 0},
        {"number": 0},
        {"warmup": 1},
        {"max_polls": 0},
        {"build_timeout_s": 0},
        {"run_timeout_s": -1},
        {"timer_resolution_ns": 0},
        {"atol": -1.0},
        {"rtol": float("inf")},
        {"max_workspace_bytes": -1},
        {"boundary": "transport"},
        {"flags": ("",)},
        {"flags": ("-o",)},
    ],
)
def test_reject_unsupported_request(change):
    with pytest.raises(ValueError):
        v.Protocol(**change)


def test_input_copy_and_bad_vectors():
    base = extract(one_dense())
    args, outputs, cases = dense_data(base)

    def create():
        return v.create(base, inputs=args, outputs=outputs, cases=cases, budget=3, config=SERIAL)

    spec = create()
    before = spec.contract.to_json()
    args["x"][:] = 0
    outputs[0][:] = 0
    assert before == spec.contract.to_json()
    assert np.any(spec.inputs["x"]) and np.any(spec.outputs[0])
    with pytest.raises(ValueError):
        spec.inputs["x"][:] = 0
    with pytest.raises(ValueError, match="input"):
        args["bad"] = args["x"]
        create()
    del args["bad"]
    key = next(iter(cases))
    prev = cases.pop(key)
    with pytest.raises(ValueError, match="case"):
        create()
    cases[key] = v.Case((prev.inputs[0].astype("int32"), prev.inputs[1]), prev.outputs)
    with pytest.raises(ValueError, match="shape|dtype"):
        create()
    cases[key] = v.Case((prev.inputs[0], prev.inputs[1] + 1), prev.outputs)
    with pytest.raises(ValueError, match="constant|weight"):
        create()
    with pytest.raises(ValueError):
        v.Contract.from_json(json.dumps({**json.loads(before), "namespace": "real"}))


@pytest.mark.parametrize("value", [1.0e10, 1.0e308])
def test_native_failure_sentinel_and_unrepresentable_samples(value):
    with pytest.raises(ValueError, match="samples"):
        v.Simulation((1e-6, value))
