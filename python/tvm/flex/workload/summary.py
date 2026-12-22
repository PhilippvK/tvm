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

"""A compact human-readable view of a workload report."""


def _number(value):
    return "?" if value is None else str(value)


def _tensor(tensor):
    return f"{tensor.dtype}[{','.join(map(_number,tensor.shape))}]"


def format_summary(report):
    """Show occurrences separately and name the workload key shared across calls."""
    lines = [
        f"{report.source_format}   {len(report.inputs)} inputs   {len(report.outputs)} outputs   "
        f"{len(report.occurrences)} calls   {len(report.workloads)} workloads",
        f"TFLite double rounding {'enabled' if report.tflite_double_rounding else 'disabled'}",
    ]
    for call in report.occurrences:
        work = report.workloads[call.workload_id]
        args = ", ".join(map(_tensor, work.inputs))
        outputs = ", ".join(map(_tensor, work.outputs))
        lines.append(f"{call.id}   {call.operator}   {call.workload_id[:14]}   {args} -> {outputs}")
        detail = []
        if work.attributes.get("variant"):
            detail.append(work.attributes["variant"])
        if work.gemm:
            g = work.gemm
            detail.append(
                f"GEMM groups {g.groups}, M {_number(g.m)}, N {_number(g.n)}, K {_number(g.k)}"
            )
        counts = work.arithmetic
        for label, n in (
            ("MACs", counts.macs),
            ("adds", counts.adds),
            ("multiplies", counts.multiplies),
            ("comparisons", counts.comparisons),
            ("divisions", counts.divisions),
        ):
            if n or (n is None and work.supported and work.reduction):
                detail.append(f"{label} {_number(n)}")
        if work.accumulator:
            acc = work.accumulator
            detail.append(f"accumulate {acc.dtype}")
            if acc.fits is False:
                detail.append("possible overflow")
        if detail:
            lines.append("    " + "   ".join(detail))
        for q in work.quantization:
            form = f"axis {q.axis}" if q.axis is not None else "per tensor"
            dynamic = " (dynamic)" if q.scale is None or q.zero_point is None else ""
            lines.append(f"    {q.role}   {q.dtype}   {form}{dynamic}")
        if call.weight:
            weight = call.weight.analysis
            lines.append(
                f"    weight {weight.raw_bytes} B   {weight.cardinality} distinct   "
                f"{_number(weight.real_zeros)}/{weight.elements} real zeros"
            )
            for c in weight.candidates:
                storage = f"{c.stored_bytes} B" if c.eligible else "unavailable"
                reason = "   " + c.reason if c.reason else ""
                lines.append(f"      {c.encoding} {storage}{reason}")
    lines.extend(f"Warning   {message}" for message in report.warnings)
    return "\n".join(lines)
