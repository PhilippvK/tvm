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

"""Inputs and native records for serial design spaces. Every duration is synthetic."""

from dataclasses import replace
import json

import tvm
from tvm import meta_schedule as ms
from tvm.flex.intrin.catalog import Catalog, builtin_catalog
from tvm.flex.intrin.schema import Codegen
from tvm.flex.target import load_profile

from compiler_fixtures import fc


def option_target(folder, kind="llvm", *, changed=False):
    """Two admitted providers differ only in their code-generation options and priority."""
    kernel = builtin_catalog().get("i8_multi4")
    second = replace(
        kernel,
        id="unrolled",
        options=Codegen(explicit_unroll=True, inline="never" if changed else "default"),
        priority=-1,
    )
    folder.mkdir()
    manifest = folder / "catalog.json"
    manifest.write_text(Catalog((kernel, second)).to_json())
    path = folder / "profile.json"
    path.write_text(
        json.dumps(
            {**load_profile("host_scalar").to_dict(), "version": 2, "catalog": manifest.name}
        )
    )
    return tvm.target.Target(
        f"{kind} -device=flex_cpu -profile={path} -intrinsics=portable_multi_dotp"
    )


def observation(db, plan, candidate, cost, *, trace=None, task=None, context=None):
    """Commit a generated trace against the real TuneContext's input."""
    task = task or candidate.task
    ex = plan.extraction
    mod = plan.for_task(task).context.mod
    record = ms.database.TuningRecord(
        trace if trace is not None else candidate.trace,
        db.commit_workload(mod),
        [cost * 1e-6] * 2,
        ex.target,
        ms.arg_info.ArgInfo.from_prim_func(mod["main"]),
        timestamp=1.0,
    )
    db.commit_tuning_record(record)
    return fc.observe(ex, task, record, correct=True, launch_ok=True, context=context)


def choose(context, task, rule="tiled"):
    report = context.generate()
    return next(
        candidate
        for candidate in report.candidates
        if candidate.task == task and candidate.rule == rule
    )
