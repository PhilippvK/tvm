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

"""Compact hierarchical text table for offline comparisons."""


def _us(value):
    return "?" if value is None else f"{value:g}"


def _total(estimate):
    if estimate.unresolved:
        return f"incomplete, known={_us(estimate.known_us)} us, missing={','.join(estimate.unresolved)}"
    return f"{_us(estimate.total_us)} us"


def format_summary(result):
    """Render region contributions once, then indent the alternatives and their tasks."""
    counts = result.counts
    lines = [
        "Serial estimate (us) | best observed " + _total(result.estimate),
        "Controls | "
        + " | ".join(f"{key}={_total(result.controls[key])}" for key in sorted(result.controls)),
        " | ".join(f"{k}={v}" for k, v in counts.to_dict().items()),
        "region  calls  executions  contribution | alternative  baseline  priority  cost (us)  status",
        "    task  record  count  mean (us)  samples  failures  trials  failed trials",
    ]
    variants = {v.id: v for v in result.study.variants}
    for region, decision in zip(result.study.regions, result.regions):
        label = f"winner={decision.winner or '-'} ({decision.reason})"
        if decision.fallback:
            label += f" fallback={decision.fallback} (unmeasured)"
        lines.append(
            f"{region.id}  {','.join(region.calls)}  x{region.executions}  "
            f"{_us(decision.cost_us)} us  {label}"
        )
        for row in decision.candidates:
            v = variants[row.id]
            why = " | " + ", ".join(row.reasons) if row.reasons else ""
            lines.append(
                f"  {v.id}  {v.control or '-'}  {v.priority}  {_us(row.cost_us)}  {row.status}{why}"
            )
            for step in row.steps:
                lines.append(
                    f"    {step.task}  {step.record or '-'}  x{step.count}  {_us(step.mean_us)}  "
                    f"{step.samples}  {step.failures}  {step.trials}  {step.failed_trials}"
                )
    for item in result.trials:
        if item.reasons:
            lines.append(f"Rejected trial {item.id} | {', '.join(item.reasons)}")
    lines.append(
        f"Separate costs | compilation={_us(result.compile_us)} us | tuning={_us(result.tuning_us)} us "
        f"| packing={_us(result.packing_us)} us | storage={result.storage_bytes} bytes"
    )
    return "\n".join(lines)
