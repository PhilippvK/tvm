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

"""Read the type-checked Relay dataflow graph without selecting a target or a schedule."""

import copy
import math

import numpy as np

import tvm
from tvm import relay, tir

from .quantization import describe_call
from .schema import Edge, Input, Occurrence, Report, Tensor, Weight
from .weights import analyze_weights, constant_id


def _prepare(mod, params):
    if (
        not isinstance(mod, tvm.IRModule)
        or "main" not in mod
        or not isinstance(mod["main"], relay.Function)
    ):
        raise ValueError("Expected a Relay IRModule with a main function")
    private = copy.deepcopy(mod)
    main = private["main"]
    known = {}
    for arg in main.params:
        key = arg.name_hint
        if key not in params:
            continue
        if key in known:
            raise ValueError(f"Ambiguous parameter {key!r}")
        value = params[key]
        hint = arg.type_annotation
        if isinstance(hint, relay.TensorType):
            if (
                str(value.dtype) != hint.dtype
                or len(value.shape) != len(hint.shape)
                or any(
                    isinstance(d, tir.IntImm) and int(d) != int(extent)
                    for d, extent in zip(hint.shape, value.shape)
                )
            ):
                raise ValueError(f"Parameter {key!r} must match {hint}")
        known[key] = value
    if known:
        private["main"] = relay.build_module.bind_params_by_name(main, known)
    return relay.transform.InferType()(private)


def _flatten(tree):
    if isinstance(tree, tuple):
        for item in tree:
            yield from _flatten(item)
    else:
        yield tree


def _attr(value):
    if isinstance(value, (tvm.ir.Array, tuple, list)):
        return tuple(_attr(v) for v in value)
    if isinstance(value, tir.IntImm):
        return bool(value) if value.dtype == "bool" else int(value)
    if isinstance(value, tir.FloatImm):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if value is None or isinstance(value, (int, float)):
        return value
    # Do not include process-dependent reprs of objects from opaque operators.
    return None


class _Graph:
    def __init__(self):
        self.symbols = {}
        self.refs = {}
        self.types = {}
        self.arrays = {}
        self.constants = {}
        self.workloads = {}
        self.weights = {}
        self.dequantized = {}
        self.calls = []
        self.warnings = []

    def _dim(self, dim):
        if isinstance(dim, tir.IntImm):
            return int(dim)
        if isinstance(dim, tir.Var):
            return self.symbols.setdefault(dim, f"d{len(self.symbols)}")
        return None

    def _ports(self, source, expr):
        ports = []

        def add(ty):
            if isinstance(ty, relay.TupleType):
                return tuple(add(t) for t in ty.fields)
            if not isinstance(ty, relay.TensorType):
                raise ValueError(f"Unsupported output type {ty} for {source}")
            tensor = Tensor(tuple(self._dim(d) for d in ty.shape), str(ty.dtype))
            edge = Edge(source, len(ports))
            self.types[edge] = tensor
            ports.append(tensor)
            return edge

        self.refs[expr] = add(expr.checked_type)
        return tuple(ports)

    def _track_constant(self, name, args, work, call_id):
        """Resolve only transparent transforms, without running a Relay lowering pass."""
        if not work.supported or not args:
            return
        source = args[0].source
        if name == "qnn.dequantize":
            self.dequantized[call_id] = (source, work.quantization[0])
            return
        view = work.op
        if view not in (
            "reshape",
            "batch_flatten",
            "expand_dims",
            "squeeze",
            "transpose",
            "layout_transform",
            "cast",
        ):
            return
        if source in self.dequantized and view != "cast":
            # Keep the integer source layout and its own quantization axis together.
            self.dequantized[call_id] = self.dequantized[source]
            return
        values = self.arrays.get(source)
        out = work.outputs[0]
        if values is None or not all(isinstance(d, int) for d in out.shape):
            return
        if view == "transpose":
            values = values.transpose(work.attributes["axes"])
        elif view == "layout_transform":
            src, dst = work.attributes["src_layout"], work.attributes["dst_layout"]
            if (
                len(src) != values.ndim
                or not src.isupper()
                or not src.isalpha()
                or sorted(src) != sorted(dst)
            ):
                return
            values = values.transpose([src.index(c) for c in dst])
        elif view == "cast":
            casts = ("int8", "uint8", "int16", "uint16", "int32", "int64", "float32", "float64")
            if out.dtype not in casts or not np.can_cast(values.dtype, out.dtype, casting="safe"):
                return
            values = values.astype(out.dtype, copy=False)
        elif values.size == math.prod(out.shape):
            values = values.reshape(out.shape)
        if values.shape == out.shape:
            self.arrays[call_id] = values

    def _weight(self, work, args):
        if work.op not in ("dense", "conv2d", "depthwise_conv2d"):
            return None
        source = args[1].source
        affine = next((q for q in work.quantization if q.role == "weight"), None)
        if source in self.dequantized:
            source, affine = self.dequantized[source]
        if source not in self.arrays:
            return None
        zero = affine.zero_point if affine else (0,)
        axis = affine.axis if affine else None
        key = source, zero, axis
        if key not in self.weights:
            evidence = analyze_weights(self.arrays[source], zero_point=zero, axis=axis)
            data = self.arrays[source]
            identity = source if source in self.constants else constant_id(data)
            self.constants.setdefault(identity, Tensor(data.shape, data.dtype.name))
            self.weights[key] = Weight(identity, evidence)
        return self.weights[key]

    def _call(self, expr, rounding):
        if not isinstance(expr.op, tvm.ir.Op):
            raise ValueError("Only primitive Relay operator calls are supported")
        name = str(expr.op.name)
        call_id = f"call{len(self.calls)}"
        args = tuple(_flatten(tuple(self.refs[arg] for arg in expr.args)))
        inputs = tuple(self.types[e] for e in args)
        outputs = self._ports(call_id, expr)
        attrs = {str(k): _attr(expr.attrs[k]) for k in expr.attrs.keys()} if expr.attrs else {}
        values = tuple(self.arrays.get(e.source) for e in args)
        workload = describe_call(name, attrs, inputs, outputs, values, rounding)
        self._track_constant(name, args, workload, call_id)
        key = workload.id
        self.workloads.setdefault(key, workload)
        if not workload.supported:
            self.warnings.append(f"{call_id}: unsupported operator {name}")
        elif name == "qnn.add":
            lhs, rhs, output = workload.quantization
            if any(q.scale is None or q.scale != output.scale for q in (lhs, rhs)):
                self.warnings.append(
                    f"{call_id}: qnn.add may round each operand before addition. "
                    "A QDQ add may give different results."
                )
        span = expr.span
        source = str(span.source_name.name) if isinstance(span, tvm.ir.Span) else None
        self.calls.append(
            Occurrence(call_id, name, key, args, self._weight(workload, args), source)
        )

    def extract(self, main, source_format, rounding):
        inputs = []
        for i, arg in enumerate(main.params):
            key = f"arg{i}"
            inputs.append(Input(key, str(arg.name_hint), self._ports(key, arg)))
        nodes = []
        relay.analysis.post_order_visit(main.body, nodes.append)
        # Relay visits a non-recursive let initializer before the uses of its variable.
        bindings = {e.var: e.value for e in nodes if isinstance(e, relay.Let)}
        for e in nodes:
            if isinstance(e, tvm.ir.Op):
                continue
            if isinstance(e, relay.Var):
                if e in bindings:
                    self.refs[e] = self.refs[bindings[e]]
            elif isinstance(e, relay.Constant):
                data = e.data.numpy()
                key = constant_id(data)
                self.arrays[key] = data
                self.constants[key] = self._ports(key, e)[0]
            elif isinstance(e, relay.Call):
                self._call(e, rounding)
            elif isinstance(e, relay.Tuple):
                self.refs[e] = tuple(self.refs[item] for item in e.fields)
            elif isinstance(e, relay.TupleGetItem):
                self.refs[e] = self.refs[e.tuple_value][e.index]
            elif isinstance(e, relay.Let):
                self.refs[e] = self.refs[e.body]
            else:
                raise ValueError(f"Unsupported Relay expression {type(e).__name__}")
        return Report(
            inputs,
            self.calls,
            self.workloads,
            tuple(_flatten(self.refs[main.body])),
            self.constants,
            self.warnings,
            source_format,
            rounding,
        )


def describe(mod, params=None, *, source_format="relay", tflite_double_rounding=None):
    """Describe the Relay main function before target-dependent rewrites.

    Parameters
    ----------
    mod : tvm.IRModule
        A Relay module, kept unmodified.
    params : dict of str to NDArray or numpy.ndarray, optional
        Bind matching names on a private copy. Unused frontend parameters are ignored.
    source_format : str
        Frontend label for the report. Does not affect workload keys.
    tflite_double_rounding : bool, optional
        Effective rounding policy. By default read the TFLite importer module marker.

    Returns
    -------
    report : tvm.flex.workload.Report
        Occurrences in postorder, with reusable descriptions and constant evidence.
    """
    return _analyze(mod, params, source_format, tflite_double_rounding)[2]


def _analyze(mod, params, source_format, rounding):
    """Keep local call references and constant views for optional graph rewrites."""
    typed = _prepare(mod, params or {})
    if rounding is None:
        rounding = bool(mod.get_attr("tir.tflite_double_rounding"))
    graph = _Graph()
    report = graph.extract(typed["main"], source_format, rounding)
    return typed, graph, report
