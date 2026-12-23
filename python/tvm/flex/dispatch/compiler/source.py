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

"""Audit what remains executable after resolving statically known tensor views."""

from dataclasses import dataclass, replace
from typing import Mapping, Tuple

from tvm import IRModule, relay

from ..._schema import _Node
from ...target.legality import _checked_graph
from ...workload import Edge
from ...workload.weights import constant_id
from ..model import _digest, _required, _unique


@dataclass(frozen=True)
class SourceMap(_Node):
    """Original call IDs map to one live call or a content-addressed constant."""

    digest: str
    outputs: Tuple[Edge, ...]
    preserved: Mapping[str, str]
    folded: Mapping[str, str]

    def _check(self):
        _required(self, "digest")
        _unique(self.preserved.values(), "physical call")
        if self.preserved.keys() & self.folded.keys():
            raise ValueError("a call cannot be both folded and executable")

    def translate(self, groups):
        """External group specifications always use the original graph's call IDs."""
        for group in groups:
            for name in group.calls:
                if name in self.folded:
                    raise ValueError(f"{name} was folded into {self.folded[name]}")
                if name not in self.preserved:
                    raise ValueError(f"unknown source call {name}")
            yield replace(group, calls=tuple(self.preserved[c] for c in group.calls))


class _Fold(relay.ExprMutator):
    def __init__(self, constants):
        super().__init__()
        self.constants = constants

    def visit_call(self, call):
        if call in self.constants:
            return self.constants[call]
        return super().visit_call(call)


def _verify(before, after, folded):
    """Check all dependencies and visible ports, including repeated uses of one result."""
    live = [op for op in before.occurrences if op.id not in folded]
    if before.inputs != after.inputs or len(live) != len(after.occurrences):
        raise ValueError("unexplained change to executable calls or inputs")
    preserved = {old.id: new.id for old, new in zip(live, after.occurrences)}
    names = {**preserved, **folded}

    def remap(edges):
        return tuple(Edge(names.get(e.source, e.source), e.port) for e in edges)

    for old, new in zip(live, after.occurrences):
        expected = replace(old, id=new.id, arguments=remap(old.arguments))
        if new != expected:
            raise ValueError(f"unexpected change to {old.id} after resolving constants")
    if remap(before.outputs) != after.outputs:
        raise ValueError("constant folding changed the output ports")
    return SourceMap(_digest("source", before), before.outputs, preserved, folded)


def prepare(typed, graph, assessment, target, runtime, config):
    """Fold only the exact, static views proved by the workload analyzer."""
    report = assessment.report
    reachable = {edge.source for edge in report.outputs}
    for op in reversed(report.occurrences):
        if op.id not in reachable:
            raise ValueError(f"unreachable source call {op.id}")
        reachable.update(e.source for e in op.arguments)
    views = {
        layer.occurrence_id: graph.arrays[layer.occurrence_id]
        for layer in assessment.layers
        if layer.constant_only and layer.occurrence_id in graph.arrays
    }
    folded = {name: constant_id(array) for name, array in views.items()}
    if not report.occurrences or len(folded) == len(report.occurrences):
        raise ValueError("no executable source calls after constant folding")
    if views:
        constants = {
            node: relay.const(views[ref.source].copy())
            for node, ref in graph.refs.items()
            if isinstance(node, relay.Call) and isinstance(ref, Edge) and ref.source in views
        }
        # Replace the body on a private module. The original source is checked
        # again during build, independently of the extracted constants.
        mod = IRModule(typed.functions, typed.type_definitions, attrs=typed.attrs)
        mod["main"] = _Fold(constants).visit(typed["main"])
        typed, graph, assessment = _checked_graph(mod, {}, target, runtime, config)
    source = _verify(report, assessment.report, folded)
    return typed, graph, assessment, source
