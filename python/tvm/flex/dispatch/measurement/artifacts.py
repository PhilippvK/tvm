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

"""Compile immutable pilot artifacts and bind the actual measured entry points."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import time
from typing import Mapping, Optional, Tuple

import tvm

from tvm.flex.intrin.artifact import artifact
from tvm.flex.intrin.tensorize import register, tensorized_tile
from .. import compiler, tuning
from ..compiler.extraction import _tir_digest
from ..model import _Document, _digest, VERSION
from ..validation import adapter
from ..validation.protocol import Import
from ..validation.verify import _check_lowered
from . import native, pilot, protocol as p


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Binary(_Document):
    """The compiled file and the specific program, input, and import contract it implements."""

    item: str
    contract: str
    program: str
    sha256: str
    file_bytes: int
    text_bytes: int
    imports: Tuple[Import, ...]
    workspace_bytes: Mapping[str, int]
    graph: Optional[compiler.Manifest] = None
    version: int = VERSION

    def _check(self):
        super()._check()
        p._hash(self.sha256)
        p._hash(self.program)
        if not 0 < self.text_bytes <= self.file_bytes:
            raise ValueError("invalid code size")


def origin(item):
    """Each control comes from one graph binary shared across context partitions."""
    if item.boundary == "scheduled" and item.label in p.CONTROLS:
        return p.Item(item.backend, "graph", item.label)
    return item


def _candidate(study, item):
    plan = study.planner.plan
    proposal = plan.initial[item.index - 1]
    return study.planner.candidates[proposal.id]


def _check_domain(study, item):
    if (
        study.base.target.kind.name != item.backend
        or (
            item.label in p.PARTITIONS
            and study.planner.plan.manifest.config.union != (item.label == "union")
        )
        or study.base.study.snapshot.protocol != study.contract.key
    ):
        raise ValueError("program and study have different deployment identities")


def _imports(study, item):
    if item.boundary == "tile":
        (matched,) = tuple(k for k in study.contract.kernels if k.id == item.label)
        return (matched,)
    return adapter.imports(study, _candidate(study, item))


def _standalone(study, item):
    state = study.base.assessment.resolution
    imports = _imports(study, item)
    if item.boundary == "tile":
        binding = register(state, item.label)
        mod = tensorized_tile(binding)
    else:
        mod = _candidate(study, item).mod
    with tvm.transform.PassContext(opt_level=0, config=dict(study.base.config)):
        # Block annotations become import pragmas during TIR lowering.
        lowered = tvm.lower(mod)["main"]
        _check_lowered(lowered, [artifact(state, k.id) for k in imports])
        lib = tvm.build(mod, target=study.base.target)
    if item.backend == "c" and any(lib.get_source().count(k.symbol + "(") < 2 for k in imports):
        raise ValueError("missing C code or use of the kernel")
    return (
        lib,
        _tir_digest(mod),
        imports,
        int(tvm.tir.analysis.calculate_workspace_bytes(lowered, 64)),
    )


def _graph(study, item, report, database, expected):
    if item.label in p.CONTROLS:
        build_control = (
            compiler.build_trivial if item.label == "trivial" else compiler.build_default
        )
        factory = build_control(study.base)
    else:
        if report is None or report.plan != study.planner.plan or report.progress.completed != 20:
            raise ValueError("a complete matching measured report is required")
        factory = tuning.replay(study.base, report, database=database, expected_manifest=expected)
    manifest = factory.flex_manifest
    if (
        len(manifest.invocations) != 3
        or len(manifest.outputs) != 4
        or manifest.outputs[0] != manifest.outputs[3]
    ):
        raise ValueError("expected three producers and a shared fourth output")
    used = {}
    for step in manifest.invocations:
        if step.call is None:
            raise ValueError("unexpected conversion")
        if item.label in p.CONTROLS:
            if step.variant != f"{step.call}.{item.label}" or step.record is not None:
                raise ValueError("changed control invocation")
        else:
            (attempt,) = tuple(a for a in report.ledger.attempts if a.id == step.record)
            candidate = study.planner.candidates[attempt.candidate]
            if attempt.status != "completed" or candidate.task != step.task:
                raise ValueError("winner lacks the paid scheduled program")
            matched = adapter.imports(study, candidate)
            functions = list(factory.function_metadata[step.symbol].tir_primfuncs.values())
            (func,) = functions
            state = study.base.assessment.resolution
            _check_lowered(func, [artifact(state, k.id) for k in matched])
            used.update((k.id, k) for k in matched)
    return factory, tuple(used[k] for k in sorted(used))


def build(folder, study, item, *, report=None, database=None, expected=None):
    """Build exactly once in a new directory. Compilation and linking precede timing."""
    _check_domain(study, item)
    if origin(item) != item:
        raise ValueError("compile the parent control graph once")
    folder = Path(folder)
    folder.mkdir()
    path = folder / "model.so"
    manifest = None
    workspace = {}
    if item.boundary == "graph":
        lib, imports = _graph(study, item, report, database, expected)
        manifest = lib.flex_manifest
        (folder / "graph.json").write_text(lib.get_graph_json())
        program = _digest("measurement.graph", (manifest, digest(folder / "graph.json")))
        for key, metadata in lib.function_metadata.items():
            (size,) = metadata.workspace_sizes.values()
            workspace[str(key)] = int(size)
    else:
        lib, program, imports, workspace["main"] = _standalone(study, item)
    # GCC handles the C source and host linking. LLVM options come from the target.
    lib.export_library(str(path), cc="gcc", options=["-O3"])
    sections = subprocess.check_output(["size", "-A", str(path)], text=True, timeout=10)
    (code,) = tuple(
        int(row.split()[1])
        for row in sections.splitlines()
        if row.split() and row.split()[0] == ".text"
    )
    return Binary(
        item.key,
        study.contract.key,
        program,
        digest(path),
        path.stat().st_size,
        code,
        imports,
        workspace,
        manifest,
    )


def validate(folder, binary, study, item):
    """Verify the deployment binding before the dynamic loader touches the local file."""
    _check_domain(study, item)
    source = origin(item)
    if source.key != binary.item or binary.contract != study.contract.key:
        raise ValueError("binary belongs to a different item or compiler")
    path = Path(folder) / "model.so"
    if path.stat().st_size != binary.file_bytes or digest(path) != binary.sha256:
        raise ValueError("binary digest mismatch")
    if source.boundary == "graph":
        if not binary.graph or binary.program != _digest(
            "measurement.graph", (binary.graph, digest(path.parent / "graph.json"))
        ):
            raise ValueError("changed graph evidence")
    else:
        if binary.imports != _imports(study, item):
            raise ValueError("different import evidence")
        if item.candidate and binary.program != _candidate(study, item).digest:
            raise ValueError("different candidate module")
    return path


def load(folder, binary, study, item, bridge, *, costs=None):
    """Separate dynamic loading and argument staging from steady-state intervals."""
    path = validate(folder, binary, study, item)
    start = time.perf_counter_ns() if costs is not None else None
    call = _bind(path, binary, study, item, bridge, costs)
    if costs is not None:
        costs["stage_ns"] = time.perf_counter_ns() - start - costs["load_ns"]
    return call


def _bind(path, binary, study, item, bridge, costs):
    """Bind the physical arrays and stage the inputs once, before the observation."""
    if item.boundary == "graph":
        graph_json = (path.parent / "graph.json").read_text()
        return native.graph(bridge, path, study.model, pilot.NAMES, graph_json, costs)
    module = native.load_module(path, costs)
    if item.boundary == "tile":
        case, initial = pilot.tile_case(study.base.assessment.resolution, item.label)
        batch = native.Batch(case, max(bridge.counts), initial=initial, counts=bridge.counts)
        symbol = "flex_tile"
    elif item.candidate:
        batch = native.Batch(study.cases[_candidate(study, item).task], 1, counts=bridge.counts)
        symbol = "main"
    else:
        name = f"call{item.index}.{item.label}"
        (symbol,) = tuple(s.symbol for s in binary.graph.invocations if s.variant == name)
        batch = native.Batch(study.controls[name], 1, counts=bridge.counts)
    call = bridge.bind(module.get_function(symbol, query_imports=True), batch)
    call.owners.append(module)
    return call
