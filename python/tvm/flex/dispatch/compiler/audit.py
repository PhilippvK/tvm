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

"""Join the requested call DAG to actual graph or AOT executor invocations."""

from dataclasses import dataclass, field
import json
from typing import NamedTuple, Optional, Tuple

from tvm import relay, tir

from ..._schema import _Node
from ...workload import Edge
from ...workload.weights import constant_id
from ..model import VERSION, Snapshot, _Document, _required
from .source import SourceMap
from .residual import ResidualReceipt


@dataclass(frozen=True)
class PatchEpilogue(_Node):
    """Two exclusive source calls executed on a patch worker's private INT32 tile."""

    bias: str
    requantize: str
    private_bytes: int

    def _check(self):
        _required(self, "bias", "requantize")
        if self.private_bytes <= 0:
            raise ValueError("invalid private epilogue storage")


class Use(NamedTuple):
    """One selected operation before executor-specific symbol allocation."""

    call: Optional[str]
    variant: Optional[str]
    task: str
    record: Optional[str]
    code: str
    epilogue: Optional[PatchEpilogue] = None
    covered: Optional[Tuple[str, ...]] = None
    candidate: Optional[str] = None
    residual: Optional[ResidualReceipt] = None

    @property
    def output(self):
        if self.covered:
            return Edge(self.covered[-1])
        return Edge(self.epilogue.requantize if self.epilogue else self.call or self.task)


@dataclass(frozen=True)
class Invocation(_Node):
    """One executor invocation. A fixed layout conversion has no source call."""

    call: Optional[str]
    variant: Optional[str]
    task: str
    record: Optional[str]
    code: str
    symbol: str
    inputs: Tuple[Edge, ...]
    epilogue: Optional[PatchEpilogue] = field(default=None, metadata={"omit_none": True})
    covered: Optional[Tuple[str, ...]] = field(default=None, metadata={"omit_none": True})
    candidate: Optional[str] = field(default=None, metadata={"omit_none": True})
    residual: Optional[ResidualReceipt] = field(default=None, metadata={"omit_none": True})

    def _check(self):
        _required(self, "task", "code", "symbol")
        if self.candidate is not None:
            _required(self, "candidate")
            if self.call is None or self.record is not None or self.epilogue:
                raise ValueError(
                    "an unmeasured candidate cannot have a tuning record or a fixed patch"
                )
        if (self.call is None) != (self.variant is None):
            raise ValueError("incomplete source invocation")
        if self.epilogue and (self.call is None or self.record is not None):
            raise ValueError("an epilogue requires a fixed source invocation")
        if self.residual and (not self.covered or len(self.inputs) != 2 or not self.candidate):
            raise ValueError("invalid residual coverage")
        count = 11 if self.residual else 3
        if self.covered is not None and (
            len(self.covered) != count
            or len(set(self.covered)) != count
            or self.call != self.covered[0]
            or self.epilogue
            or (self.record is None and self.candidate is None)
        ):
            raise ValueError("invalid epilogue coverage")
        if self.call is None and self.record is not None:
            raise ValueError("a fixed conversion cannot have a record")


@dataclass(frozen=True)
class Manifest(_Document):
    """A plan checked against the generated executor, in execution order."""

    source: SourceMap
    snapshot: Snapshot
    invocations: Tuple[Invocation, ...]
    outputs: Tuple[Edge, ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        live = [item.call for item in self.invocations if item.call is not None]
        for item in self.invocations:
            if item.covered:
                live.extend(item.covered[1:])
            if item.epilogue:
                live.extend((item.epilogue.bias, item.epilogue.requantize))
        if sorted(live) != sorted(self.source.preserved):
            raise ValueError("missing or duplicated source invocation")


def _input(name):
    return Edge("input/" + name)


def _constant(data):
    return Edge(constant_id(data.numpy()))


def _graph(factory, outputs):
    """Read the actual parameter bytes, call edges and result aliases."""
    graph = json.loads(factory.get_graph_json())
    params = factory.get_params()
    nodes = {}
    actual = []

    def edge(entry):
        index, port = entry[:2]
        if index not in nodes or port:
            raise ValueError("invalid invocation edge")
        return nodes[index]

    for index, node in enumerate(graph["nodes"]):
        if node["op"] == "null":
            name = node["name"]
            nodes[index] = _constant(params[name]) if name in params else _input(name)
        elif node["op"] == "tvm_op" and len(actual) < len(outputs):
            nodes[index] = outputs[len(actual)]
            actual.append((node["attrs"]["func_name"], tuple(map(edge, node["inputs"]))))
        else:
            raise ValueError("unexpected executor invocation")
    return actual, tuple(map(edge, graph["heads"]))


def _aot_symbols(factory):
    # Read the actual runner, including separate symbols for identical code
    # when the AOT memory planner specialized the two callers differently.
    symbols = []

    def visit(node):
        if not isinstance(node, tir.Call):
            return
        if getattr(node.op, "name", "") in (
            "tir.tvm_call_cpacked",
            "tir.tvm_call_packed",
            "tir.call_extern",
        ):
            if node.args and isinstance(node.args[0], tir.StringImm):
                symbols.append(str(node.args[0].value))

    for mod in factory.lowered_ir_mods.values():
        if "__tvm_main__" in mod:
            tir.stmt_functor.post_order_visit(mod["__tvm_main__"].body, visit)
    return symbols


def _aot(factory, outputs):
    """Check the final call_lowered dataflow and independently verify the emitted runner."""
    actual = []
    values = {}

    def resolve(expr):
        # AOT introduces device annotations and a sequence of let bindings.
        while isinstance(expr, relay.Let):
            values[expr.var] = resolve(expr.value)
            expr = expr.body
        if expr in values:
            return values[expr]
        if isinstance(expr, relay.Var):
            return (_input(expr.name_hint),)
        if isinstance(expr, relay.Constant):
            return (_constant(expr.data),)
        if isinstance(expr, relay.Tuple):
            return tuple(edge for part in expr.fields for edge in resolve(part))
        if isinstance(expr, relay.Call):
            if expr.op.name == "on_device":
                return resolve(expr.args[0])
            if expr.op.name == "call_lowered" and len(actual) < len(outputs):
                inputs = resolve(expr.args[1])
                values[expr] = (outputs[len(actual)],)
                actual.append((str(expr.args[0].name_hint), inputs))
                return values[expr]
        raise ValueError("unsupported invocation in lowered AOT graph")

    mains = list(factory.function_metadata["__tvm_main__"].relay_primfuncs.values())
    if len(mains) != 1:
        raise ValueError("expected one AOT invocation graph")
    heads = resolve(mains[0].body)
    if _aot_symbols(factory) != [name for name, _ in actual]:
        raise ValueError("AOT invocation sequence differs from the lowered graph")
    return actual, heads


def ordered_uses(body, uses):
    """Count each produced value once, independently of its number of users."""
    expected = []
    edges = {}

    def edge(expr):
        if isinstance(expr, relay.Var):
            return _input(expr.name_hint)
        if isinstance(expr, relay.Constant):
            return _constant(expr.data)
        return edges[expr]

    def visit(node):
        if isinstance(node, relay.Call) and isinstance(node.op, relay.Function):
            use = uses[node]
            edges[node] = use.output
            expected.append((use, tuple(map(edge, node.args))))

    def results(expr):
        if isinstance(expr, relay.Tuple):
            for part in expr.fields:
                yield from results(part)
        else:
            yield edge(expr)

    relay.analysis.post_order_visit(body, visit)
    if len(expected) != len(uses):
        raise ValueError("unreachable planned invocation")
    return expected, tuple(results(body))


def audit(factory, ex, expected):
    """An unexpected executor rewrite invalidates the plan before the factory escapes."""
    planned, heads = expected
    outputs = [use.output for use, _ in planned]
    read = _graph if hasattr(factory, "get_graph_json") else _aot
    actual, ports = read(factory, outputs)
    if len(actual) != len(planned) or ports != heads:
        raise ValueError("changed executor invocation count or result ports")
    rows = []
    for (symbol, inputs), (use, arguments) in zip(actual, planned):
        if arguments != inputs:
            raise ValueError(f"invocation {symbol} changed its operands")
        metadata = factory.function_metadata.get(symbol)
        if metadata is None or not metadata.relay_primfuncs:
            raise ValueError(f"no primitive for invocation {symbol}")
        for fn in metadata.relay_primfuncs.values():
            if fn.attrs is None or str(fn.attrs.get("flex.code", "")) != use.code:
                raise ValueError(
                    f"invocation {symbol} does not match the selected code for {use.task}"
                )
        rows.append(Invocation(**use._asdict(), symbol=symbol, inputs=inputs))
    return Manifest(ex.source, ex.study.snapshot, rows, ports)
