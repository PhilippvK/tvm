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

"""Compile typed source assignments through the existing Relay executor factories."""

from tvm import autotvm, relay, target, transform

from ...target.legality import prepare_lowering
from ..model import _digest
from .history import checked_records


class _Materializer(relay.ExprMutator):
    def __init__(self, ex, plan, records):
        super().__init__()
        self.ex = ex
        tasks = {t.id: t for t in ex.study.tasks}
        variants = {v.id: v for v in ex.study.variants}
        self.bindings = {}
        self.history = {}
        for region in ex.study.regions:
            for name in region.calls:
                assignment = plan.result.assignments[name] if plan else None
                vid = assignment.variant if assignment else region.fallback
                if vid is None:
                    raise ValueError(f"{name} has no selected implementation")
                step = next(step for step in variants[vid].steps if name in step.calls)
                task = tasks[step.task]
                scheduled = None
                if task.use_meta_schedule:
                    if not assignment or assignment.record not in records:
                        raise ValueError(f"missing selected trace for {name}")
                    scheduled = plan.scheduled[assignment.record]
                # Independent of the source ID and actual constant bytes. The latter
                # are passed as operands and never substituted across occurrences.
                code = _digest("code", (task.tir, task.abi, task.kernel, task.options, scheduled))
                if scheduled:
                    self.history[code] = records[assignment.record]
                p = ex._primitives[vid, name]
                function = p.function.with_attr("flex.code", code)
                if scheduled:
                    function = function.with_attr("flex.replay", 1)
                self.bindings[name] = (function, p.arguments)
        self.sources = {}
        self.visited = set()

    def materialize(self, typed, graph, assessment):
        self.ex.study.validate(assessment)
        self.sources = graph.refs
        typed["main"] = self.visit(typed["main"])
        if self.visited != self.bindings.keys():
            raise ValueError("unaccounted source calls in planned lowering")
        return relay.transform.InferType()(typed)

    def visit_call(self, call):
        name = getattr(self.sources.get(call), "source", None)
        if name not in self.bindings:
            raise ValueError(f"unsupported source call {name}")
        function, args = self.bindings[name]
        inputs = [self.visit(call.args[x]) if isinstance(x, int) else x for x in args]
        self.visited.add(name)
        return relay.Call(function, inputs, span=call.span)


def _build(ex, plan, records, mod_name):
    builder = _Materializer(ex, plan, records)
    config = dict(ex.config)
    config["relay.backend.flex_records"] = builder.history
    targets = target.Target.canon_multi_target_and_host(ex.target, None)
    with transform.PassContext(opt_level=0, config=config):
        mod, params = prepare_lowering(
            ex._typed, {}, ex.target, ex.runtime, ex.config, plan=builder
        )
        return relay.build_module._build_prepared(
            mod,
            targets,
            autotvm.utils.EmptyContext(),
            params=params,
            executor=ex.executor,
            runtime=ex.runtime,
            mod_name=mod_name,
        )


def build_default(extraction, *, mod_name="default"):
    """Build the fixed baseline while isolating even a conflicting active database."""
    return _build(extraction, None, {}, mod_name)


def build(extraction, selection, *, database=None, mod_name="default"):
    """Revalidate a complete saved selection and apply only its selected native traces."""
    records = checked_records(extraction, selection, database)
    return _build(extraction, selection, records, mod_name)
