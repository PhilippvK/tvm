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
from ..target.execution import GroupResolution
from .model import Binding
from .layouts import conversions, physical_workload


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
            cpu_ids=plan.cpu_ids if isinstance(resolution, GroupResolution) else None,
            parallel=task.schedule == "auto_llvm",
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
        bindings = Binding.for_task(
            assessment.report, (calls[name] for name in step.calls), bool(task.reuse_proof)
        )
        if bindings != task.bindings:
            yield "binding"
        if "direct_qnn" in task.options or not task.canonicalize:
            from .compiler.qnn import contract

            anchor = calls[step.calls[0]]
            work = assessment.report.workloads[anchor.workload_id]
            try:
                view = physical_workload(work, task.layout)
                expected = contract(view, anchor.weight is not None)
                if (
                    task.canonicalize
                    or (task.kernel and "crt" not in task.options)
                    or task.activation
                    or task.options.get("direct_qnn") != expected
                ):
                    yield "direct_qnn"
            except ValueError:
                yield "direct_qnn"
        if "crt_residual" in task.options:
            from .compiler.residual import validate

            try:
                validate(assessment, available, step, task)
            except (TypeError, ValueError, KeyError) as err:
                yield f"residual: {err}"
        elif "fusion" in task.options:
            from .compiler.fusion import policy

            try:
                expected = policy(assessment.report, [calls[n] for n in step.calls], task.layout)
                if (
                    task.options["fusion"] != expected
                    or (task.kernel and "crt" not in task.options and "im2col" not in task.options)
                    or task.activation
                    or step.count != 1
                    or bool(task.options.get("tir.tflite_double_rounding"))
                    != expected["double_rounding"]
                ):
                    yield "fusion"
            except ValueError:
                yield "fusion"
        yield from _execution(assessment.resolution, available, task)
        for name in step.calls:
            layer = layers[name]
            yield from layer.scalar_errors
            anchor = name == step.calls[0] or "fusion" not in task.options
            if anchor and task.packing and calls[name].weight is None:
                yield "packing"
            if "crt" in task.options:
                from .compiler.crt import validate

                if not anchor:
                    continue
                try:
                    work = assessment.report.workloads[calls[name].workload_id]
                    validate(assessment.resolution, available, task, work)
                except (TypeError, ValueError, KeyError) as err:
                    yield f"crt: {err}"
            elif task.kernel is not None:
                if not anchor:
                    continue
                if task.layout:
                    from ..target.legality import _layer

                    call = calls[name]
                    try:
                        view = physical_workload(
                            assessment.report.workloads[call.workload_id], task.layout
                        )
                    except ValueError as err:
                        yield str(err)
                        continue
                    if task.options.get("physical_workload") == view.id:
                        layer = _layer(assessment.resolution, call, view, layer.constant_only)
                if "im2col" in task.options:
                    from .compiler.patch_panel import validate

                    try:
                        work = assessment.report.workloads[calls[name].workload_id]
                        if task.layout:
                            if task.options.get("physical_workload") != view.id:
                                raise ValueError("stale physical patch layout")
                            work = view
                        validate(assessment.resolution, task, work)
                    except (ValueError, KeyError) as err:
                        yield f"panel: {err}"
                else:
                    yield from _kernel(assessment.resolution, task, layer)
            if anchor and task.layout is not None:
                yield from layer.rewrite_blockers


def check_edges(assessment, study, by_region):
    """Deduplicate common views only when some fixed boundary always requires them."""
    shared = {e.id for e in study.shared if e.kind == "conversion"}
    guaranteed = set()
    issues = {}
    for region in study.regions:
        variants = by_region[region.id]
        common = set(shared) if variants else set()
        for v in variants:
            try:
                required = {e.id for e in conversions(assessment, region, v, study.tasks)}
            except ValueError as err:
                issues[v.id] = [str(err)]
                common.clear()
                continue
            common.intersection_update(required)
            provided = {e.id for e in v.charges if e.kind == "conversion"}
            issues[v.id] = [
                f"missing conversion {edge}" for edge in sorted(required - provided - shared)
            ] + [f"unexpected conversion {edge}" for edge in sorted(provided - required)]
        guaranteed.update(common)
    if shared - guaranteed:
        raise ValueError(f"shared conversions must be unconditional: {sorted(shared - guaranteed)}")
    return issues
