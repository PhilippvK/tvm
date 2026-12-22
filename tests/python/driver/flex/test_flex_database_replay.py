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

"""Check strict Relay database replay on the host without measurement or search."""

import numpy as np
import pytest
import tvm
import tvm.testing
from tvm import relay, tir, meta_schedule as ms
from tvm.driver import flex
from tvm.driver.flex.main import main


@tvm.testing.requires_llvm
@pytest.mark.parametrize("identity", [True, False])
def test_strict_database_replay(tmp_path, identity):
    data = relay.var("x", shape=(2, 8), dtype="float32")
    weight = np.arange(32, dtype="float32").reshape(4, 8)
    mod = tvm.IRModule.from_expr(relay.Function([data], relay.nn.dense(data, relay.const(weight))))
    target = "llvm -num-cores=1"
    tasks = ms.relay_integration.extract_tasks(mod, target, params={}, include_simple_tasks=True)
    assert tasks
    path = tmp_path / "raw"
    path.mkdir()
    db = ms.database.JSONDatabase(work_dir=str(path))
    for task in tasks:
        tir_mod = task.dispatched[0]
        if identity:
            sch = tir.Schedule(tir_mod)
        else:
            (sch,) = ms.space_generator.trivial_schedule_space().generate_design_space(tir_mod)
        sch.enter_postproc()
        for kind, latency in (("c", 0.125), (target, 0.25)):
            db.commit_tuning_record(
                ms.database.TuningRecord(
                    sch.trace, db.commit_workload(tir_mod), [latency], tvm.target.Target(kind)
                )
            )
    filtered = tmp_path / "llvm"
    archive = tmp_path / "best.tar"
    assert main(["db", "filter", str(path), "--target-kind", "llvm", "-o", str(filtered)]) == 0
    assert main(["db", "prune", str(filtered), "-o", str(archive)]) == 0
    # Dispatch bit 4 requires an actual database hit on each lowered workload.
    package = flex.compile(
        flex.Model(mod, {}),
        target=target,
        ms_db=str(archive),
        metascheduler_dispatch=4,
        package_path=str(tmp_path / "compiled.tar"),
    )
    x = np.arange(16, dtype="float32").reshape(2, 8) - 5
    output = flex.run(package, device="cpu", inputs={"x": x}).outputs["output_0"]
    np.testing.assert_array_equal(output, x @ weight.T)


@tvm.testing.requires_llvm
def test_strict_database_miss(tmp_path):
    data = relay.var("x", shape=(2, 8), dtype="float32")
    weight = relay.const(np.ones((4, 8), dtype="float32"))
    mod = tvm.IRModule.from_expr(relay.Function([data], relay.nn.dense(data, weight)))
    empty = tmp_path / "empty"
    empty.mkdir()
    ms.database.JSONDatabase(work_dir=str(empty))
    with pytest.raises(tvm.error.TVMError):
        flex.compile(
            flex.Model(mod, {}),
            target="llvm -num-cores=1",
            ms_db=str(empty),
            metascheduler_dispatch=4,
            package_path=str(tmp_path / "missing.tar"),
        )
