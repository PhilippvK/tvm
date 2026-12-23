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

"""Opt-in extraction of complete, serial FLEX alternatives from a private Relay graph."""

from collections import defaultdict
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Tuple

import tvm
from tvm import relay
from tvm.meta_schedule import ExtractedTask
from tvm.meta_schedule.relay_integration import _extract_flex_primitives
from tvm.relay.backend import Executor, Runtime
from tvm.tir.analysis import estimate_tir_flops

from ...target.legality import Assessment, _checked_graph
from ..model import Region, Resources, Snapshot, Step, Study, Task, Variant, _digest
from .materialize import Primitive, primitive


@dataclass(frozen=True)
class Link:
    """Physical uses before task grouping. Distinct from the native tuning weight."""

    region: str
    variant: str
    calls: Tuple[str, ...]
    task: str
    count: int


@dataclass(frozen=True)
class Extraction:
    """In-memory TIR, source mappings and evidence needed to reproduce a study."""

    assessment: Assessment
    study: Study
    tasks: Mapping[str, ExtractedTask]
    search_tasks: Tuple[str, ...]
    links: Tuple[Link, ...]
    target: tvm.target.Target
    executor: Executor
    runtime: Runtime
    config: Mapping[str, object]
    _typed: tvm.IRModule
    _primitives: Mapping[Tuple[str, str], Primitive]


def _automatic(layer, state):
    # The unmodified priority choice and scalar identity are separate controls.
    yield "default", layer.selected, "fixed", 0
    yield "trivial", None, "identity", 0
    yield "scalar", None, "serial", 0
    for candidate in layer.candidates:
        if not candidate.reasons:
            key = candidate.kernel_id
            yield key, key, "tensorize", state.profile.catalog.get(key).priority


def _tir_digest(mod):
    # Compare structural equality as well before sharing or replaying a record.
    return _digest("tir", mod.script(show_meta=True))


def _bind(assessment, occurrence, native, expr, kernel, mode, abi, numerical, proof, config):
    task = Task.bind(
        assessment,
        "pending",
        (occurrence.id,),
        tir=_tir_digest(native.dispatched[0]),
        compute=str(native.task_name),
        schedule=mode,
        abi=abi,
        space=mode,
        numerical=numerical,
        equality="structural",
        kernel_id=kernel,
        packing=expr.packing,
        reuse_proof=proof,
        use_meta_schedule=mode != "fixed",
        options=config,
    )
    return replace(task, id=f"{kernel or 'scalar'}.{mode}.{task.digest[:16]}")


def _infer(primitives):
    # Run inference on the actual function objects subsequently used by the build.
    mod = tvm.IRModule({f"f{i}": p.function for i, p in enumerate(primitives)})
    typed = relay.transform.InferType()(mod)
    return [replace(p, function=typed[f"f{i}"]) for i, p in enumerate(primitives)]


def extract(
    mod,
    target,
    params=None,
    *,
    numerical,
    protocol,
    toolchain,
    runtime=None,
    executor=None,
    reuse_proof=None,
    include_simple_tasks=False,
    pass_config=None,
):
    """Extract native unscheduled modules and per-occurrence choices. Runs no tuner."""
    target = target if isinstance(target, tvm.target.Target) else tvm.target.Target(target)
    if target.device_name != "flex_cpu":
        raise ValueError("planned extraction requires -device=flex_cpu")
    runtime = runtime or Runtime("cpp")
    executor = executor or Executor("graph")
    config = dict(pass_config or {})
    if set(config) - {"tir.tflite_double_rounding"}:
        raise ValueError("unsupported pass configuration for planned lowering")
    if mod.get_attr("tir.tflite_double_rounding"):
        config["tir.tflite_double_rounding"] = True
    with tvm.transform.PassContext(opt_level=0, config=config):
        typed, graph, a = _checked_graph(mod, params, target, runtime, config)
    if a.resolution.threads != 1:
        raise ValueError("FLEX planned lowering currently requires a serial target")
    snap = Snapshot.capture(
        a,
        compiler=str(tvm.support.libinfo()["GIT_COMMIT_HASH"]),
        toolchain=toolchain,
        protocol=protocol,
        resources=Resources(a.resolution.runtime.mode, 1, 0),
    )
    calls = {
        ref.source: c
        for c, ref in graph.refs.items()
        if isinstance(c, relay.Call) and hasattr(ref, "source")
    }
    regions = []
    pending = []
    constants = {}
    bodies = []
    for occ, layer in zip(a.report.occurrences, a.layers):
        region = Region.bind(
            a, occ.id, (occ.id,), numerical=numerical, fallback=occ.id + ".default"
        )
        regions.append(region)
        for label, kernel, mode, priority in _automatic(layer, a.resolution):
            bodies.append(primitive(calls[occ.id], occ, a, graph, constants, kernel))
            pending.append((region, occ, label, kernel, mode, priority))

    with tvm.transform.PassContext(opt_level=0, config=config):
        bodies = _infer(bodies)
    extracted = _extract_flex_primitives([p.function for p in bodies], target, config)
    if len(extracted) != len(pending):
        raise ValueError("incomplete FLEX extraction")
    abi = f"{executor}/{runtime}"
    variants = []
    tasks = {}
    programs = {}
    primitives = {}
    sites = defaultdict(set)
    links = []
    search = set()
    for (region, occ, label, kernel, mode, priority), native, p in zip(pending, extracted, bodies):
        t = _bind(a, occ, native, p, kernel, mode, abi, numerical, reuse_proof, config)
        if tasks.setdefault(t.id, t) != t or not tvm.ir.structural_equal(
            programs.setdefault(t.id, native).dispatched[0], native.dispatched[0]
        ):
            raise ValueError(f"task collision for {t.id}")
        vid = f"{region.id}.{label}"
        steps = (Step(t.id, region.calls),)
        control = label if label in ("default", "trivial") else None
        variants.append(Variant(vid, region.id, region.interface, steps, priority, control))
        primitives[vid, occ.id] = p
        sites[t.id].add(occ.id)
        links.append(Link(region.id, vid, region.calls, t.id, 1))
        if not control and (
            include_simple_tasks or estimate_tir_flops(native.dispatched[0]) >= 100
        ):
            search.add(t.id)

    study = Study(snap, regions, tuple(tasks.values()), variants)
    study.validate(a)
    native_tasks = {
        key: ExtractedTask(
            key, v.mod, target, v.dispatched, len(sites[key]), group=tasks[key].compute
        )
        for key, v in programs.items()
    }
    return Extraction(
        a,
        study,
        MappingProxyType(native_tasks),
        tuple(sorted(search)),
        tuple(links),
        target,
        executor,
        runtime,
        MappingProxyType(config),
        typed,
        MappingProxyType(primitives),
    )
