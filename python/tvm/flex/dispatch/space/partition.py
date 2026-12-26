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

"""Preserve occurrence ownership and partition only demonstrably compatible tasks."""

from dataclasses import replace
from types import MappingProxyType

from tvm.meta_schedule import ExtractedTask

from ..compiler.extraction import _tir_digest
from ..model import _digest
from .blocks import compatible_tir, owner
from .model import Config, Group, Manifest, check_options


def _contract(task, block):
    values = task.to_dict()
    for key in ("id", "tir", "kernel"):
        del values[key]
    if block is not None and block.kernel:
        provider = block.kernel.to_dict()
        for key in ("id", "priority", "options"):
            del provider[key]
        values["provider"] = provider
    elif task.kernel:
        values["provider"] = task.kernel.to_dict()
    return values


def differences(extraction, left, right):
    """Explain why two tasks in the same extraction cannot share a TuneContext."""
    tasks = {t.id: t for t in extraction.study.tasks}
    a, b = tasks[left], tasks[right]
    x, y = owner(extraction, a), owner(extraction, b)
    u, v = _contract(a, x), _contract(b, y)
    first, second = u.pop("provider", {}), v.pop("provider", {})
    reasons = {key for key in u.keys() | v.keys() if u.get(key) != v.get(key)}
    reasons.update(key for key in first.keys() | second.keys() if first.get(key) != second.get(key))
    modules = extraction.tasks
    if not compatible_tir(modules[left].dispatched[0], modules[right].dispatched[0], x, y):
        reasons.add("tir")
    return tuple(sorted(reasons))


def _partition(ex, config):
    included = set(ex.search_tasks)
    buckets = {}
    excluded = {}
    for task in ex.study.tasks:
        if task.schedule in ("fixed", "identity"):
            excluded[task.id] = "control"
            continue
        if task.id not in included:
            excluded[task.id] = "simple"
            continue
        mod = ex.tasks[task.id].dispatched[0]
        if _tir_digest(mod) != task.tir:
            raise ValueError(f"{task.id} extracted TIR digest changed")
        if config.finite_rules == ("fused_local",) and "fusion" not in task.options:
            excluded[task.id] = "unsupported"
            continue
        block = owner(ex, task)
        if block is None:
            excluded[task.id] = "unsupported"
            continue
        key = _digest("space.contract", _contract(task, block)) if config.union else task.id
        groups = buckets.setdefault(key, [])
        for members in groups:
            if not differences(ex, members[0].id, task.id):
                members.append(task)
                break
        else:
            groups.append([task])
    return [g for groups in buckets.values() for g in groups], excluded


def _bind(tasks, config, seed, snapshot):
    """Key each task by the complete context, without changing its code or physical ABI."""
    identity = "flex." + _digest(
        "space.context", (snapshot, config, seed, tuple(t.digest for t in tasks))
    )
    bound = {}
    for task in tasks:
        new = replace(task, space=identity)
        name = task.kernel.id if task.kernel else "scalar"
        bound[task.id] = replace(new, id=f"{name}.search.{new.digest[:16]}")
    return identity, bound


def prepare(ex, config=Config(), *, seed):
    """Return a private extraction with versioned task and context identities."""
    if ex.generation is not None:
        raise ValueError("the extraction already has a space policy")
    check_options(config, seed)
    ex.study.validate(ex.assessment)
    groups, excluded = _partition(ex, config)
    tasks = {t.id: t for t in ex.study.tasks}
    contexts = []
    for group in groups:
        identity, bound = _bind(group, config, seed, ex.study.snapshot)
        tasks.update(bound)
        links = [replace(link, task=bound[link.task].id) for link in ex.links if link.task in bound]
        contexts.append(Group(identity, [t.id for t in bound.values()], links))
    manifest = Manifest(ex.study.snapshot, config, seed, contexts, excluded)
    variants = []
    for variant in ex.study.variants:
        steps = [replace(step, task=tasks[step.task].id) for step in variant.steps]
        variants.append(replace(variant, steps=steps))
    study = replace(ex.study, tasks=tuple(tasks.values()), variants=variants)
    study.validate(ex.assessment)
    native = {}
    for key, source in ex.tasks.items():
        name = tasks[key].id
        native[name] = (
            source
            if key == name
            else ExtractedTask(
                name,
                source.mod,
                source.target,
                source.dispatched,
                source.weight,
                group=source.group,
            )
        )
    return replace(
        ex,
        study=study,
        generation=manifest,
        tasks=MappingProxyType(native),
        links=tuple(replace(link, task=tasks[link.task].id) for link in ex.links),
        search_tasks=tuple(sorted(t for group in contexts for t in group.tasks)),
    )
