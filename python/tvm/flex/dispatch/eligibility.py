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

"""Recheck eligibility for each use of a task against its own source occurrences."""

from ..target import plan_execution
from .model import Binding
from .layouts import conversions


def _execution(resolution, available, task):
    plan = task.execution
    if plan.threads > available.workers:
        yield "worker_capacity"
    if task.scratch_bytes + plan.threads * task.private_bytes > available.scratch_bytes:
        yield "scratch"
    try:
        expected = plan_execution(
            resolution,
            family=plan.family,
            threads=plan.threads,
            topology=available.topology or None,
            pinning_supported=available.pinning,
        )
    except ValueError as err:
        yield f"execution: {err}"
    else:
        if expected != plan:
            yield "execution_plan"


def _kernel(resolution, task, layer):
    ref = task.kernel
    match = next((c for c in layer.candidates if c.kernel_id == ref.id), None)
    if match is None:
        yield "kernel_unavailable"
        return
    yield from (r.code for r in match.reasons)
    if match.kernel_digest != ref.digest:
        yield "kernel_digest"
    if match.family != task.execution.family:
        yield "kernel_family"
    entry = resolution.profile.catalog.get(ref.id)
    if entry.implementation.provider != ref.provider:
        yield "kernel_provider"
    if match.packed_bytes and not task.packing:
        yield "packing"


def check_variant(assessment, available, region, variant, tasks, calls, layers):
    """Report all independent failures, including blockers supplied by the fixture."""
    yield from variant.blocked
    if variant.interface.numerical != region.interface.numerical:
        yield "numerical"
    if (variant.interface.inputs, variant.interface.outputs) != (
        region.interface.inputs,
        region.interface.outputs,
    ):
        yield "interface"
    for step in variant.steps:
        task = tasks[step.task]
        if task.numerical != region.interface.numerical:
            yield "numerical"
        if (
            tuple(
                Binding.of(assessment.report, calls[name], bool(task.reuse_proof))
                for name in step.calls
            )
            != task.bindings
        ):
            yield "binding"
        yield from _execution(assessment.resolution, available, task)
        for name in step.calls:
            layer = layers[name]
            yield from layer.scalar_errors
            if task.packing and calls[name].weight is None:
                yield "packing"
            if task.kernel is not None:
                yield from _kernel(assessment.resolution, task, layer)
            if task.layout is not None:
                yield from layer.rewrite_blockers
    try:
        required = {e.id for e in conversions(assessment, region, variant, tasks.values())}
    except ValueError as err:
        yield str(err)
    else:
        provided = {e.id for e in variant.charges if e.kind == "conversion"}
        for edge in sorted(required - provided):
            yield f"missing conversion {edge}"
        for edge in sorted(provided - required):
            yield f"unexpected conversion {edge}"
