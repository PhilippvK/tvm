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

"""Validate a whole schedule before applying the shared FLEX postprocessor."""

from collections import Counter

import tvm
from tvm import tir
from tvm.meta_schedule.postproc import PyPostproc
from tvm.meta_schedule.utils import derived_object

from ...intrin.tensorize import register
from ..compiler.kernel import tensorize_update
from .blocks import check_kernel
from .rules import Recipe, TAG, decision, prefix


def inspect_prefix(policy, sch):
    """Reject missing, moved, duplicated or stale ownership before resolving providers."""
    tagged = {}

    def inspect(node):
        if isinstance(node, tir.Block) and TAG in node.annotations:
            if node.name_hint in tagged:
                raise ValueError("duplicate owner")
            tagged[node.name_hint] = node

    tir.stmt_functor.post_order_visit(sch.mod["main"].body, inspect)
    labels = {str(block.annotations[TAG]) for block in tagged.values()}
    if len(labels) != 1:
        raise ValueError("missing or conflicting generator owner")
    recipe = Recipe.from_json(labels.pop())
    choice = policy.choice(recipe.task)
    if set(tagged) != {owner.name for owner in choice.owners}:
        raise ValueError("generator owner changed")
    for owner in choice.owners:
        if owner.kernel:
            check_kernel(tagged[owner.name], owner.kernel, policy.state)
    factor = decision(policy, recipe, sch.trace)
    expected = prefix(policy, recipe, factor)
    # This also verifies loop order, storage, axis ownership and all unannotated
    # helpers. Only prefixes reproducible by the declared serial rules are legal.
    if not tvm.ir.structural_equal(expected.mod, sch.mod):
        raise ValueError("schedule outside the declared serial space")
    expected.enter_postproc()
    if expected.trace.as_json() != sch.trace.as_json():
        raise ValueError("unexpected serial trace or postprocessing boundary")
    return recipe, factor


def _check_imports(sch, bindings):
    """Prove that the selected artifacts and update calls reached the scheduled TIR."""
    calls = Counter()
    imports = Counter()

    def visit(node):
        if isinstance(node, tir.Call) and node.op.same_as(tvm.ir.Op.get("tir.call_extern")):
            name = node.args[0].value
            if name.startswith("flex_uk_"):
                calls[name] += 1
        if isinstance(node, (tir.For, tir.Block)):
            for key in ("pragma_import_c", "pragma_import_llvm"):
                if key in node.annotations:
                    value = node.annotations[key]
                    imports[(key, getattr(value, "value", str(value)))] += 1
        if isinstance(node, tir.AttrStmt) and node.attr_key in (
            "pragma_import_c",
            "pragma_import_llvm",
        ):
            imports[(node.attr_key, node.value.value)] += 1

    tir.stmt_functor.post_order_visit(sch.mod["main"].body, visit)
    expected = {("pragma_" + b.artifact.pragma, b.artifact.payload) for b in bindings}
    if calls != Counter(b.artifact.symbol for b in bindings) or imports != Counter(expected):
        raise ValueError("scheduled imports or kernel calls differ from the selected providers")


def _finish(sch, choice, recipe, bindings):
    imported = set()
    for owner in choice.owners:
        block = sch.get_block(owner.name)
        sch.unannotate(block, TAG)
        if owner.kernel:
            binding = bindings[owner.kernel.id]
            # Retain exact payload evidence in the native trace, including LLVM code.
            sch.annotate(block, "flex.artifact_digest", binding.artifact.integrity)
            sch.unannotate(block, "flex.artifact_digest")
            outer = tensorize_update(sch, block, binding, column=-1 if recipe.order == "mn" else 0)
            # Unrolling the update must never clone the imported microkernel.
            if binding.artifact.key not in imported:
                sch.annotate(outer, "pragma_" + binding.artifact.pragma, binding.artifact.payload)
                imported.add(binding.artifact.key)
    if recipe.rule == "fused_local":
        from ..compiler.fusion import local_accumulator

        local_accumulator(sch)
    _check_imports(sch, [bindings[b.kernel.id] for b in choice.owners if b.kernel])


def finish(policy, sch):
    """Validate all owners together. A failed trial must never fall back to scalar."""
    recipe, factor = inspect_prefix(policy, sch)
    choice = policy.choice(recipe.task)
    bindings = {}
    for owner in choice.owners:
        if owner.kernel and owner.kernel.id not in bindings:
            bindings[owner.kernel.id] = register(policy.state, owner.kernel.id, embed_import=False)
    if len(choice.owners) > 1:
        # One malformed late block must not leave the earlier blocks tensorized.
        _finish(sch.copy(), choice, recipe, bindings)
    _finish(sch, choice, recipe, bindings)
    return recipe, factor


@derived_object
class SerialPostproc(PyPostproc):
    """One immutable postprocessor for all providers and serial rules in the union."""

    def __init__(self, policy):
        self.policy = policy

    def _initialize_with_tune_context(self, context):
        if context.task_name != self.policy.id:
            raise ValueError("foreign FLEX postprocessor context")

    def apply(self, sch):
        try:
            finish(self.policy, sch)
        except (ValueError, TypeError, tvm.error.TVMError):
            return False
        return True

    def clone(self):
        return SerialPostproc(self.policy)
