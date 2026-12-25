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

"""Physical owners of the opt-in LLVM evolutionary branch."""

from dataclasses import dataclass

from ..model import _digest


@dataclass(frozen=True)
class Stream:
    """One native search per ordinary contraction, with private observations."""

    task: str
    context: str
    seed: int


def ordinary(ex, task):
    """Only direct NT INT8 reductions have a verified host search contract."""
    if task.schedule != "serial" or task.kernel or task.packing or task.layout:
        return False
    if ex.assessment.report.workloads[task.bindings[0].workload].op != "dense":
        return False
    func = ex.tasks[task.id].dispatched[0]["main"]
    args = [func.buffer_map[p] for p in func.params]
    return (
        [str(b.dtype) for b in args] == ["int8", "int8", "int32"]
        and all(len(b.shape) == 2 for b in args)
        and task.execution.threads == 1
    )


def streams(planner):
    """Keep distinct physical contracts separate even when TIR shapes match."""
    manifest = planner.plan.manifest
    if not manifest.config.evolutionary:
        return ()
    ex = planner.extraction
    if (
        ex.target.kind.name != "llvm"
        or ex.runtime.name != "cpp"
        or ex.executor.name != "graph"
        or ex.deployment
        or int(ex.target.attrs.get("num-cores", 1)) != 1
    ):
        raise ValueError("LLVM evolutionary search requires a one-core host graph with C++ runtime")
    eligible = {c.task for c in planner.plan.candidates}
    result = []
    for task in ex.study.tasks:
        if task.id in eligible and ordinary(ex, task):
            group = manifest.for_task(task.id)
            if group.tasks != (task.id,):
                raise ValueError("an ordinary LLVM stream requires its own context")
            key = _digest("llvm.stream.v1", (manifest.seed, group.id, task.digest))
            result.append(Stream(task.id, group.id, 1 + int(key[:16], 16) % (2 ** 31 - 2)))
    if not result:
        raise ValueError("include a finite rule and a searchable ordinary INT8 dense call")
    return tuple(result)
