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

"""Bind numerical references to the original and the space-specific task identities."""

from dataclasses import dataclass, replace
import json
from types import MappingProxyType
from typing import Mapping, Tuple
import subprocess

import numpy as np
import tvm
from tvm import relay
from tvm.flex.intrin.artifact import artifact
from tvm.flex.intrin.harness import _host
from tvm.flex.workload.weights import constant_id
from .. import compiler as fc, features, space, tuning
from ..model import _digest
from .protocol import Case, Contract, Import, Protocol, Tensor, freeze


def _host_config(base):
    state = base.assessment.resolution
    if state.runtime.mode == "cpp":
        _host(base.target)
        if base.executor.name != "graph":
            raise ValueError("host verification requires the graph executor")
    elif (
        state.kind != "c"
        or state.profile.core.isa.arch != "portable"
        or base.executor.name != "aot"
        or any(state.options.get(k) for k in ("mcpu", "mtriple", "march", "mattr", "mabi"))
    ):
        raise ValueError("CRT verification requires the portable C AOT host shim")
    elif bool(base.runtime.attrs.get("system-lib", False)) and (
        str(base.executor.attrs.get("interface-api", "packed")) == "c"
        or bool(base.executor.attrs.get("unpacked-api", False))
    ):
        raise ValueError(
            "the CRT system-lib registry requires packed operators and a packed interface"
        )
    return {
        "gcc": subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip(),
        "machine": subprocess.check_output(["gcc", "-dumpmachine"], text=True).strip(),
        "llvm": str(tvm.support.libinfo()["LLVM_VERSION"]),
    }


def _imports(base):
    state = base.assessment.resolution
    for name in sorted({t.kernel.id for t in base.study.tasks if t.kernel}):
        entry = state.profile.catalog.get(name)
        code = artifact(state, name)
        yield Import(
            name,
            entry.implementation.provider,
            entry.implementation.revision,
            entry.digest,
            code.symbol,
            code.integrity,
        )


def _tensor(info, array, role):
    if tuple(map(int, info.shape)) != array.shape or str(info.dtype) != array.dtype.name:
        raise ValueError(f"{role} shape or dtype mismatch")


def _outputs(ty):
    if isinstance(ty, relay.TupleType):
        for field in ty.fields:
            yield from _outputs(field)
    else:
        yield ty


def _validate(base, inputs, outputs, cases, protocol):
    fn = base._typed["main"]
    if {p.name_hint for p in fn.params} != set(inputs):
        raise ValueError("model input names differ from the extracted source")
    for p in fn.params:
        _tensor(p.checked_type, inputs[p.name_hint], "model input")
    for ty, y in zip(_outputs(fn.checked_type.ret_type), outputs, strict=True):
        _tensor(ty, y, "model output")
    if set(cases) != set(base.search_tasks):
        raise ValueError("need a physical case for each searchable task")
    original = {task.id: task for task in base.study.tasks}
    for task, case in cases.items():
        if not isinstance(case, Case):
            raise ValueError("expected a Case for each searchable task")
        func = base.tasks[task].dispatched[0]["main"]
        args = case.inputs + case.outputs
        if len(args) != len(func.params) or len(case.outputs) != 1:
            raise ValueError("expected a single output following the input arguments")
        for p, arg in zip(func.params, args):
            _tensor(func.buffer_map[p], arg, "task argument")
        limit = protocol.max_argument_bytes
        if limit is not None and sum(x.nbytes for x in args) > limit:
            raise ValueError("argument storage exceeds the protocol limit")
        for link in base.links:
            if link.task != task:
                continue
            live = base.source.preserved[link.calls[0]]
            primitive = base._primitives[link.variant, live]
            for arg, value in zip(primitive.arguments, case.inputs, strict=True):
                if isinstance(arg, relay.Constant):
                    if constant_id(arg.data.numpy()) != constant_id(value):
                        raise ValueError("physical constant disagrees with compiler packing")
                elif arg == 1:
                    weight = original[task].bindings[0].weight
                    if weight and not original[task].reuse_proof and constant_id(value) != weight:
                        raise ValueError("weight disagrees with source constant")


@dataclass(frozen=True)
class Study:
    """A synthetic compatibility domain and its process-local compiler objects."""

    contract: Contract
    base: fc.Extraction
    planner: tuning.Planner
    cases: Mapping[str, Case]
    inputs: Mapping[str, np.ndarray]
    outputs: Tuple[np.ndarray, ...]

    def validate(self):
        """Detect changed bindings or mutable ndarray metadata before a submission."""
        c = self.contract
        if (
            self.planner.plan.manifest.snapshot.protocol != c.key
            or self.planner.plan.manifest.snapshot != self.base.study.snapshot
            or str(self.base.target) != c.target
            or _host_config(self.base) != c.host
            or {k: Tensor.capture(x) for k, x in self.inputs.items()} != c.inputs
            or tuple(map(Tensor.capture, self.outputs)) != c.outputs
        ):
            raise ValueError("changed validation contract or model inputs")
        if set(self.cases) != set(self.planner.extraction.search_tasks):
            raise ValueError("invalid task cases")
        for original, bound in zip(self.base.links, self.planner.extraction.links, strict=True):
            if (
                bound.task in self.cases
                and self.cases[bound.task].signature != c.cases[original.task]
            ):
                raise ValueError("validation case no longer matches the contract")

    def model(self, mode="kernel", **options):
        """Use a separate cost-model scope even for identical TIR on another protocol."""
        return features.model(self.base.target, mode, protocol=self.contract.key, **options)


def create(
    base,
    *,
    inputs,
    outputs,
    cases,
    budget,
    protocol=Protocol(),
    seed=1,
    config=space.Config(),
    baseline="both",
):
    """Freeze a validation study before applying the existing allocation policy."""
    if not isinstance(protocol, Protocol) or base.generation is not None:
        raise ValueError("expected a protocol and an unprepared compiler extraction")
    inputs = MappingProxyType({name: freeze(x) for name, x in inputs.items()})
    outputs = tuple(map(freeze, outputs))
    _validate(base, inputs, outputs, cases, protocol)
    abi = json.loads(base.study.tasks[0].abi)
    contract = Contract(
        protocol,
        base.study.snapshot,
        base.source.digest,
        _digest("validation.study", base.study),
        str(base.target),
        abi["executor"],
        abi["runtime"],
        _host_config(base),
        {name: Tensor.capture(x) for name, x in inputs.items()},
        tuple(map(Tensor.capture, outputs)),
        {k: c.signature for k, c in cases.items()},
        tuple(_imports(base)),
    )
    # The descriptor has no branch IDs from a particular partition. Bind it
    # before space.prepare makes the context, task and paid attempt identities.
    snapshot = replace(base.study.snapshot, protocol=contract.key)
    base = replace(base, study=replace(base.study, snapshot=snapshot))
    planner = tuning.create(base, budget=budget, seed=seed, config=config, baseline=baseline)
    mapped = {}
    for previous, current in zip(base.links, planner.extraction.links, strict=True):
        if previous.task in cases:
            mapped[current.task] = cases[previous.task]
    if set(mapped) != set(planner.extraction.search_tasks):
        raise ValueError("unmatched validation case after binding the generation policy")
    return Study(contract, base, planner, MappingProxyType(mapped), inputs, outputs)
