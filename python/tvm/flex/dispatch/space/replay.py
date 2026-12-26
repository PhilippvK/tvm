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

"""Check raw schedule evidence before deserializing native Tensorize instructions."""

from dataclasses import replace

from ...intrin.artifact import artifact
from ...intrin.tensorize import Binding
from .partition import _bind
from .postproc import finish
from .rules import Recipe, TAG, prefix, program


def checked_groups(ex):
    """Tie the supplied generator description back to the extracted tasks and links."""
    manifest = ex.generation
    tasks = {t.id: t for t in ex.study.tasks}
    if manifest.snapshot != ex.study.snapshot or set(manifest.excluded) != set(tasks) - set(
        ex.search_tasks
    ):
        raise ValueError("generator snapshot or exclusions changed")
    result = {}
    for group in manifest.contexts:
        if not set(group.tasks).issubset(tasks):
            raise ValueError("unknown generator task")
        # Extraction uses the scheduling mode as the initial space identity.
        original = [replace(tasks[t], space=tasks[t].schedule) for t in group.tasks]
        identity, bound = _bind(original, manifest.config, manifest.seed, manifest.snapshot)
        if identity != group.id or any(tasks[t] != bound[t] for t in group.tasks):
            raise ValueError("generator configuration or task identity changed")
        if tuple(link for link in ex.links if link.task in bound) != group.links:
            raise ValueError("generator ownership changed")
        result.update((t, group) for t in group.tasks)
    if set(result) != set(ex.search_tasks):
        raise ValueError("generator tasks changed")
    return result


def _recipe(record):
    # TVM's trace representation wraps StringImm inputs in one extra pair of quotes.
    tags = [
        inputs
        for kind, inputs, attrs, _ in record.instructions
        if kind == "Annotate" and attrs == [TAG]
    ]
    if not tags or any(len(args) != 2 or not isinstance(args[1], str) for args in tags):
        raise ValueError("missing generator tag")
    labels = {args[1] for args in tags}
    if len(labels) != 1:
        raise ValueError("conflicting generator tags")
    value = labels.pop()
    if not (value.startswith('"') and value.endswith('"')):
        raise ValueError("expected a string annotation")
    return Recipe.from_json(value[1:-1])


def _factor(recipe, decisions):
    if recipe.rule in ("serial", "fused_local"):
        if decisions:
            raise ValueError("unexpected sampling")
        return None
    if not decisions:
        raise ValueError("missing tile decision")
    factors = []
    for _, pair in decisions:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(n) is not int or n < 1 for n in pair)
        ):
            raise ValueError("invalid tile decision")
        factors.append(pair[1])
    if len(set(factors)) != 1:
        raise ValueError("inconsistent row tiles")
    return factors[0]


def _matching_artifacts(policy, recipe, record):
    """Check all declared import bytes and call identities before touching the registry."""
    expected = []
    names = []
    imported = set()
    for owner in policy.choice(recipe.task).owners:
        if owner.kernel:
            code = artifact(policy.state, owner.kernel.id)
            binding = Binding(owner.kernel, code, embed_import=False)
            names.append(binding.name)
            expected.append(("flex.artifact_digest", '"' + code.integrity + '"'))
            if code.key not in imported:
                expected.append(("pragma_" + code.pragma, '"' + code.payload + '"'))
                imported.add(code.key)
    found = []
    for kind, inputs, attrs, _ in record.instructions:
        if (
            kind == "Annotate"
            and attrs
            and attrs[0] in ("flex.artifact_digest", "pragma_import_c", "pragma_import_llvm")
        ):
            if len(inputs) != 2 or len(attrs) != 1:
                return False
            found.append((attrs[0], inputs[1]))
    return found == expected and record.intrinsics == names


def expected_program(ex, group, task, record):
    """Regenerate the entire serial trace independently, including imports and options."""
    try:
        recipe = _recipe(record)
        if recipe.task != task.id or recipe.context != group.id:
            return None, "generator_branch"
        policy = program(ex, group)
        factor = _factor(recipe, record.trace[1])
        sch = prefix(policy, recipe, factor)
        sch.enter_postproc()
        insts, decisions = sch.trace.as_json()
        if record.instructions[: len(insts)] != insts or decisions != record.trace[1]:
            return None, "generator_trace"
    except (ValueError, TypeError):
        return None, "generator_trace"
    if not _matching_artifacts(policy, recipe, record):
        return None, "generator_trace"
    # Only the chosen verified artifacts may enter a worker's registry.
    finish(policy, sch)
    if sch.trace.as_json() != record.trace:
        return None, "generator_trace"
    return sch.mod, None
