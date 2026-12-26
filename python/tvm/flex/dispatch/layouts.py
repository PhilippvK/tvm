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

"""Check explicit convolution assignments and enumerate physical activation conversions."""

from dataclasses import dataclass, replace
from typing import Optional

from .._schema import _Node
from ..workload import Edge
from .model import ConvLayout


@dataclass(frozen=True)
class ConvGeometry(_Node):
    connectivity: str
    pointwise: Optional[bool]
    encoding: str
    multiplier: Optional[int]


def conv_geometry(work):
    """Separate group connectivity, spatial extent and physical weight channel encoding."""
    if work.op not in ("conv2d", "depthwise_conv2d"):
        raise ValueError("layout requires a recognized convolution")
    attrs = work.attributes
    groups = attrs["groups"]
    channels = work.inputs[0].shape[attrs["data_layout"].index("C")]
    outputs = work.outputs[0].shape[attrs["out_layout"].index("C")]
    axis = attrs["kernel_layout"]
    o, i = (work.inputs[1].shape[axis.index(c)] for c in "OI")
    dims = attrs["kernel_size"]
    pointwise = tuple(dims) == (1, 1) if all(type(d) is int for d in dims) else None
    if not all(type(d) is int for d in (channels, outputs, o, i)):
        raise ValueError("unresolved convolution channels")
    if min(channels, outputs, groups) < 1 or channels % groups or outputs % groups:
        raise ValueError("invalid channel grouping")
    kind = "ordinary" if groups == 1 else "depthwise" if groups == channels else "grouped"
    multiplier = outputs // channels if kind == "depthwise" else None
    if (o, i) == (outputs, channels // groups):
        encoding = "flat"
    elif kind == "depthwise" and (o, i) == (channels, multiplier):
        encoding = "split"
    else:
        raise ValueError("unsupported weight channel encoding")
    return ConvGeometry(kind, pointwise, encoding, multiplier)


def conv_layout(work, data, kernel, output=None):
    """Remap physical axes of per-channel parameters while preserving logical channel order."""
    output = data if output is None else output
    for layout, axes in ((data, "NCHW"), (kernel, "OIHW"), (output, "NCHW")):
        if sorted(layout) != sorted(axes):
            raise ValueError(f"unsupported layout {layout!r}")
    facts = conv_geometry(work)
    original = work.attributes
    maps = {
        0: (original["data_layout"], data),
        1: (original["kernel_layout"], kernel),
        -1: (original["out_layout"], output),
    }
    axes = {}
    for q in work.quantization:
        if q.axis is not None:
            src, dst = maps[q.index]
            indices = (q.axis,) if isinstance(q.axis, int) else q.axis
            axes[q.role] = tuple(dst.index(src[i]) for i in indices)
    return ConvLayout(data, kernel, output, facts.encoding, axes)


def physical_workload(work, layout):
    """Permute an unblocked convolution while retaining its logical channel map."""
    if layout is None:
        return work
    expected = conv_layout(work, layout.data, layout.kernel, layout.output)
    if expected.axes != layout.axes:
        raise ValueError("qnn_axis")
    if expected.encoding != layout.encoding:
        raise ValueError("channel_encoding")
    attrs = work.attributes

    def permute(tensor, source, dest):
        shape = tuple(tensor.shape[source.index(axis)] for axis in dest)
        return replace(tensor, shape=shape, axes=tuple(dest))

    inputs = list(work.inputs)
    inputs[0] = permute(inputs[0], attrs["data_layout"], layout.data)
    inputs[1] = permute(inputs[1], attrs["kernel_layout"], layout.kernel)
    output = permute(work.outputs[0], attrs["out_layout"], layout.output)
    quantization = []
    for q in work.quantization:
        if q.axis is not None:
            axes = layout.axes[q.role]
            q = replace(q, axis=axes[0] if len(axes) == 1 else axes)
        quantization.append(q)
    attrs = dict(
        attrs, data_layout=layout.data, kernel_layout=layout.kernel, out_layout=layout.output
    )
    return replace(
        work, inputs=inputs, outputs=(output,), attributes=attrs, quantization=quantization
    )


@dataclass(frozen=True)
class Conversion(_Node):
    """One materialized activation view, potentially read by several consumers."""

    edge: Edge
    before: str
    after: str

    @property
    def id(self):
        return f"{self.edge.source}.{self.edge.port}:{self.before}->{self.after}"


def activation_input(report, call, work, source):
    """Prove a single layout-carrying operand, including a constant on either side of add.

    Do not infer a semantic axis from an extent. E.g. H and C may be equal.
    A residual, a spatial broadcast or an unknown operator ends propagation.
    """
    op = call.operator
    index = 0
    if op == "add":
        dynamic = [
            i for i, edge in enumerate(call.arguments) if edge.source not in report.constants
        ]
        if len(dynamic) != 1:
            return None
        index = dynamic[0]
    elif op not in ("nn.bias_add", "qnn.requantize", "clip", "nn.relu"):
        return None
    original = source.get(call.arguments[index])
    data = work.inputs[index]
    if (
        original not in ("NHWC", "NCHW")
        or len(data.shape) != 4
        or len(work.outputs) != 1
        or work.outputs[0].shape != data.shape
    ):
        return None
    axis = original.index("C")
    if op == "nn.bias_add" and work.attributes["axis"] % 4 != axis:
        return None
    if op == "qnn.requantize" and any(q.axis not in (None, axis) for q in work.quantization):
        return None
    if op == "add":
        shape = work.inputs[1 - index].shape
        padded = (1,) * (4 - len(shape)) + shape
        if len(padded) != 4 or any(
            n != 1 and (i != axis or n != data.shape[axis]) for i, n in enumerate(padded)
        ):
            return None
    return index


def logical_layouts(report):
    """Infer original layouts once in topological order, independently of any chosen plan."""
    source = {}
    for call in report.occurrences:
        work = report.workloads[call.workload_id]
        index = activation_input(report, call, work, source)
        for port, out in enumerate(work.outputs):
            original = "".join(out.axes)
            if index is not None:
                original = source[call.arguments[index]]
            source[Edge(call.id, port)] = original
    return source


def activation_inputs(call, work, task, source):
    """Return layout requirements shared by edge enumeration and graph pricing."""
    for i, (edge, tensor) in enumerate(zip(call.arguments, work.inputs)):
        if task and task.layout and i == 1:
            continue
        original = "".join(tensor.axes) or source.get(edge, "")
        requested = original
        if task and task.layout and i == 0:
            requested = task.layout.data
        if task and task.activation and i == task.activation.index:
            requested = task.activation.data
        if requested:
            yield edge, original, requested


def conversions(assessment, region, variant, tasks):
    """Return all required views exactly once, including restoration at external outputs.

    Only channel-preserving weight permutations of constants are modeled offline.
    The public helper also lets fixtures attach costs to the exact required edges.
    """
    report = assessment.report
    by_id = {t.id: t for t in tasks}
    assigned, tails, absorbed = {}, {}, set()
    for step in variant.steps:
        task = by_id[step.task]
        if "fusion" in task.options:
            tails[step.calls[0]] = step.calls[-1]
            absorbed.update(step.calls[1:])
        if task.layout is not None or task.activation is not None:
            if len(step.calls) != 1 and step.calls[0] not in tails:
                raise ValueError("layout requires one proven source or fused reduction")
            assigned[step.calls[0]] = task
    if not assigned:
        return ()
    # An unassigned consumer expects the original view, even on unnamed axes.
    source = logical_layouts(report)
    formats = {}
    required = {}

    def consume(edge, original, requested):
        # A layout-neutral producer such as add has unnamed axes. A
        # convolution consumer supplies its original, typed interpretation.
        before = formats.get(edge) or original
        if before != requested:
            if not before or not requested:
                raise ValueError("unknown activation layout")
            item = Conversion(edge, before, requested)
            required[item.id] = item

    members = set(region.calls)
    for call in report.occurrences:
        if call.id not in members or call.id in absorbed:
            continue
        work = report.workloads[call.workload_id]
        task = assigned.get(call.id)
        spec = task.layout if task else None
        if task and task.activation:
            index = activation_input(report, call, work, source)
            if index != task.activation.index or source[Edge(call.id, 0)] != task.activation.source:
                raise ValueError("invalid activation layout for this source")
        if spec is not None:
            view = physical_workload(work, spec)
            attrs = work.attributes
            if spec.kernel != attrs["kernel_layout"] and (not task.packing or call.weight is None):
                raise ValueError(
                    "packing: a kernel permutation needs an offline constant transform"
                )
            if task.kernel and view != work and task.options.get("physical_workload") != view.id:
                raise ValueError("kernel needs evidence for the transformed layout")
        for args in activation_inputs(call, work, task, source):
            consume(*args)
        if task and task.activation:
            spec = task.activation
        for i in range(len(work.outputs)):
            edge = Edge(tails.get(call.id, call.id), i)
            original = source[edge]
            formats[edge] = spec.output if spec is not None else original
    for port in region.interface.outputs:
        original = "".join(port.tensor.axes) or source.get(port.edge, "")
        consume(port.edge, original, original)
    return tuple(required[k] for k in sorted(required))
