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

"""Check standalone programs and final graph calls on the host without clocks."""

from dataclasses import replace
import numpy as np
import pytest

from tvm.flex.dispatch import validation as v
from compiler_fixtures import CPU, extract, get_task
from validation_fixtures import study, samples, SERIAL, pointwise, dense_data


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_dense_variants_dynamic_shared_output_and_imports(tmp_path, kind):
    spec = study(target=CPU.replace("llvm", kind), budget=8, multiple=True)
    path = tmp_path / "study"
    session = v.Session.create(spec, path)
    tasks = {l.task: l.variant for l in spec.planner.extraction.links}
    costs = {"call0.i8_multi4": 1, "call1.i8_dot4": 2, "call2.scalar": 3}
    for proposal in spec.planner.plan.initial:
        item = session.step(samples(costs.get(tasks[proposal.task], 8)))
        assert item.status == "completed", session.outcomes[-1]
    result = session.verify()
    assert result == v.Verification.from_json(result.to_json())
    assert result.outputs == spec.contract.outputs
    assert len(result.manifest.invocations) == 3 and result.conversions == 0
    assert {k.id for k in result.imports} == {"i8_dot4", "i8_multi4"}
    assert tuple(c.variant for c in result.manifest.invocations) == tuple(costs)
    assert session.report().selection.result.estimate.total_us == pytest.approx(6)
    assert v.Session.resume(spec, path).verify(expected=result) == result
    with pytest.raises(ValueError, match="verification|differ"):
        session.verify(expected=replace(result, outputs=spec.contract.outputs[:1]))


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_pointwise_crossing_layout_and_float_oracle(tmp_path, kind):
    spec = pointwise(CPU.replace("llvm", kind))
    session = v.Session.create(spec, tmp_path / "pointwise")
    for p in spec.planner.plan.initial:
        item = session.step(
            samples(1 if p.task == get_task(spec.planner.extraction, "chain.YX", 0).id else 5)
        )
        assert item.status == "completed", session.outcomes[-1]
    result = session.verify()
    assert result.conversions == 2 and len(result.manifest.invocations) == 4
    assert [k.id for k in result.imports] == ["f32_dot4"]
    assert session.report().selection.result.estimate.total_us == pytest.approx(7)


@pytest.mark.parametrize("kind", ["llvm", "c"])
def test_portable_tiles_and_late_tflite_rounding(kind):
    from tvm.flex.intrin.harness import check_tile

    target = CPU.replace("llvm", kind)
    for kernel in ("i8_dot4", "i8_multi4"):
        assert check_tile(target, kernel).dtype == np.int32
    assert v.check_rounding(target) == (60, -60)


def test_wrong_whole_model_is_rejected_after_correct_standalone(tmp_path):
    from compiler_fixtures import one_dense
    from planning_fixtures import SCALAR

    base = extract(one_dense(), target=SCALAR)
    inputs, outputs, cases = dense_data(base)
    spec = v.create(
        base, inputs=inputs, outputs=(outputs[0] + 1,), cases=cases, config=SERIAL, budget=1
    )
    session = v.Session.create(spec, tmp_path / "study")
    with pytest.raises(ValueError, match="incomplete|selection|coverage|record"):
        session.verify()
    assert session.step(samples(2)).status == "completed"
    with pytest.raises(ValueError, match="inference output_mismatch"):
        session.verify()
    with pytest.raises(ValueError, match="requires"):
        session.verify(mlf=tmp_path / "graph.tar")
    assert not list(tmp_path.rglob("verify-*"))


def test_audit_rejects_lost_standalone_import_and_changed_lowering(tmp_path, monkeypatch):
    from tvm.flex.dispatch.validation import journal, verify

    spec = study(target=CPU, budget=3)
    path = tmp_path / "evidence"
    session = v.Session.create(spec, path)
    for proposal in spec.planner.plan.initial:
        kernel = next(
            t.kernel for t in spec.planner.extraction.study.tasks if t.id == proposal.task
        )
        assert session.step(samples(1 if kernel else 6)).status == "completed"
    with monkeypatch.context() as m:
        original = verify.artifact

        def damaged(*args):
            code = original(*args)
            return type(
                "Different", (), dict(pragma=code.pragma, payload="wrong", symbol=code.symbol)
            )

        m.setattr(verify, "artifact", damaged)
        with pytest.raises(ValueError, match="inference import payload"):
            session.verify()
    state = journal.load(path)
    journal.save(
        path, replace(state, outcomes=tuple(replace(item, imports=()) for item in state.outcomes))
    )
    with pytest.raises(ValueError, match="standalone|imports"):
        v.Session.resume(spec, path).verify()
