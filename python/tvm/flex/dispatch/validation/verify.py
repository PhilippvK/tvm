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

"""Audit selected inference calls against standalone evidence, then check outputs."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Tuple

import tvm
from tvm import tir
from tvm.contrib.popen_pool import PopenWorker
from tvm.flex.intrin.artifact import artifact

from .. import tuning
from ..compiler import Manifest
from ..model import _Document, _Node, VERSION
from . import adapter, journal
from .protocol import Import, Tensor, compare


@dataclass(frozen=True)
class CRTReport(_Node):
    """Properties of a linked AOT artifact on the host."""

    entry_point: str
    interface: str
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    workspace_bytes: int
    static_workspace_bytes: int
    constants_bytes: int
    packed_bytes: int
    symbols: Tuple[str, ...]
    absent_static_symbols: Tuple[str, ...]
    operators: Tuple[str, ...]


@dataclass(frozen=True)
class Verification(_Document):
    """Content and lowering identities, independent of temporary paths and timestamps."""

    contract: str
    plan: str
    manifest: Manifest
    imports: Tuple[Import, ...]
    outputs: Tuple[Tensor, ...]
    conversions: int
    crt: Optional[CRTReport] = None
    version: int = VERSION


def _check_lowered(func, artifacts):
    imports = []
    calls = []

    def visit(node):
        if isinstance(node, tir.AttrStmt) and node.attr_key in (
            "pragma_import_c",
            "pragma_import_llvm",
        ):
            imports.append((str(node.attr_key), str(node.value.value)))
        if isinstance(node, tir.Call) and node.op == tvm.ir.Op.get("tir.call_extern"):
            calls.append(str(node.args[0].value))

    tir.stmt_functor.post_order_visit(func.body, visit)
    if sorted(imports) != sorted(("pragma_" + k.pragma, k.payload) for k in artifacts):
        raise ValueError("inference import payload differs from the standalone artifact")
    if sorted(calls) != sorted(k.symbol for k in artifacts):
        raise ValueError("inference kernel calls differ from standalone calls")


def _audit(study, state, factory):
    attempts = {a.id: a for a in state.ledger.attempts}
    evidence = {item.attempt: item for item in state.outcomes}
    used = {}
    for step in factory.flex_manifest.invocations:
        matched = ()
        if step.call is not None:
            paid = attempts.get(step.record)
            if paid is None or paid.status != "completed":
                raise ValueError("selected invocation has no successful standalone attempt")
            candidate = study.planner.candidates[paid.candidate]
            matched = adapter.imports(study, candidate)
            if candidate.task != step.task or evidence[paid.id].imports != matched:
                raise ValueError("standalone evidence differs from the selected task or imports")
        metadata = factory.function_metadata.get(step.symbol)
        if metadata is None or len(metadata.tir_primfuncs) != 1:
            raise ValueError("missing or ambiguous inference function metadata")
        functions = list(metadata.tir_primfuncs.values())
        artifacts = [artifact(study.base.assessment.resolution, k.id) for k in matched]
        _check_lowered(functions[0], artifacts)
        used.update((k.id, k) for k in matched)
    return tuple(used[k] for k in sorted(used))


def _graph(path, inputs):
    from tvm.contrib import graph_executor

    module = tvm.runtime.load_module(path)
    graph = graph_executor.GraphModule(module["default"](tvm.cpu()))
    graph.run(**inputs)
    return tuple(graph.get_output(i).numpy() for i in range(graph.get_num_outputs()))


def run_worker(func, args, protocol):
    """Keep arbitrary generated machine code in a bounded child process."""
    worker = PopenWorker()
    try:
        return adapter._worker_call(worker, func, args, protocol.run_timeout_s)
    finally:
        worker.kill()


def verify(study, folder, state, *, expected, mlf):
    """Rebuild the validated selection, including graph conversions and dynamic inputs."""
    is_crt = study.base.runtime.name == "crt"
    if mlf is not None:
        if not is_crt:
            raise ValueError("MLF export requires C AOT and CRT")
        if Path(mlf).exists():
            raise ValueError("MLF destination already exists")
    report = study.planner.report(state.ledger, database=folder)
    factory = tuning.replay(
        study.base,
        report,
        database=folder,
        expected_manifest=expected.manifest if expected else None,
    )
    matched = _audit(study, state, factory)
    manifest = factory.flex_manifest
    protocol = study.contract.protocol
    crt = None
    with TemporaryDirectory(prefix="flex-verify-") as work:
        if is_crt:
            from .crt import link

            archive = Path(work) / "model.tar"
            crt, outputs = link(study, factory, matched, archive)
        else:
            path = str(Path(work) / "graph.so")
            factory.export_library(path, cc="gcc", options=list(protocol.flags))
            outputs = run_worker(_graph, (path, dict(study.inputs)), protocol)
        outcome = compare(study.outputs, outputs, protocol)
        if not outcome.ok:
            raise ValueError(f"inference {outcome.reason} at output {outcome.index}")
        result = Verification(
            study.contract.key,
            study.planner.plan.id,
            manifest,
            matched,
            tuple(map(Tensor.capture, outputs)),
            sum(i.call is None for i in manifest.invocations),
            crt,
        )
        if expected is not None and result != expected:
            raise ValueError("verification differs from saved evidence")
        if mlf is not None:
            journal.publish_new(Path(mlf), archive.read_bytes())
        return result
