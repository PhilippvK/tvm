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

from ...target.execution import GroupResolution
from ...target.legality import prepare_lowering
from ...workload import Edge
from ..model import ActivationLayout, _digest
from ..layouts import Conversion
from .extraction import _abi, _tir_digest
from .history import checked_programs
from .source import prepare
from .parallel import CPUDeployment, fixed_program, placements, validate_weights
from .audit import Manifest, Use, audit, ordered_uses
from .residual import receipt as residual_receipt


class _Materializer:
    def __init__(
        self,
        ex,
        plan,
        replayed,
        *,
        trivial=False,
        fixed=None,
        candidate=None,
        patch_epilogue=None,
        preflight=None,
        crt_schedules=None,
        residual_providers=None,
        convolutions=None,
    ):
        saved = {}
        if fixed is not None:
            if not isinstance(fixed, Manifest):
                raise TypeError("fixed replay requires a compiler Manifest")
            if fixed.source != ex.source or fixed.snapshot != ex.study.snapshot:
                raise ValueError("stale fixed source, target or deployment")
            saved = {r.call: r for r in fixed.invocations if r.call is not None}
            fused = [r.call for r in fixed.invocations if r.epilogue]
            if fused != ([] if patch_epilogue is None else [patch_epilogue]):
                raise ValueError("fixed replay requires the same explicit patch epilogue")
        self.patch_epilogue = patch_epilogue
        self.required = set(preflight.copies if preflight else ())
        proposed = {step.calls[0]: step for step in preflight.steps} if preflight else {}
        self.ex = ex
        tasks = {t.id: t for t in ex.study.tasks}
        variants = {v.id: v for v in ex.study.variants}
        self.bindings = {}
        self.absorbed = set()
        self.tails = {}
        self.uses = {}
        self.expected = ()
        source_names = {live: name for name, live in ex.source.preserved.items()}
        cpu_ids = placements(ex.call_cpu_ids, ex.source, ex.deployment)
        self.programs = {}
        self.tasks = tasks
        for key in ("tir.usmp.algorithm", "tir.usmp.enable"):
            if any(t.options.get(key) != ex.config.get(key) for t in tasks.values()):
                raise ValueError("stale USMP memory planner")
        abi = _abi(ex.target, ex.executor, ex.runtime)
        if any(t.abi != abi for t in tasks.values()):
            raise ValueError("stale executor, target or runtime ABI")
        for region in ex.study.regions:
            fallback = region.fallback
            if trivial:
                controls = [
                    v.id
                    for v in variants.values()
                    if v.region == region.id and v.control == "trivial" and not v.blocked
                ]
                if len(controls) != 1:
                    raise ValueError(f"{region.id} requires one eligible trivial control")
                fallback = controls[0]
            for name in region.calls:
                if name in self.absorbed:
                    continue
                assignment = plan.result.assignments[name] if plan else None
                previous = saved.get(source_names[name])
                choice = proposed[source_names[name]] if preflight else None
                if choice is not None:
                    vid = choice.variant
                elif previous is not None:
                    if previous.variant != fallback or previous.record is not None:
                        raise ValueError("expected a fixed default assignment")
                    vid = previous.variant
                else:
                    vid = assignment.variant if assignment else fallback
                    if candidate is not None:
                        matched = [
                            v.id
                            for v in variants.values()
                            if v.region == region.id
                            and any(s.task == candidate[0].id and name in s.calls for s in v.steps)
                        ]
                        if matched:
                            # A single-site candidate must not select unrelated
                            # schedules from the same extraction column.
                            vid = matched[0]
                if vid is None:
                    raise ValueError(f"{name} has no selected implementation")
                step = next(step for step in variants[vid].steps if name in step.calls)
                task = tasks[step.task]
                residual = residual_receipt(task)
                covered = None
                if choice and (
                    task.id != choice.task
                    or tuple(source_names[c] for c in step.calls) != choice.calls
                ):
                    raise ValueError("stale candidate coverage")
                if len(step.calls) > 1:
                    if (
                        step.calls[0] != name
                        or not (
                            plan
                            or choice
                            or "crt" in task.options
                            or residual
                            or (ex.affinity_timing and "im2col" in task.options)
                        )
                        or "fusion" not in task.options
                    ):
                        raise ValueError("unsupported composite invocation")
                    for member in step.calls[1:] if plan else ():
                        other = plan.result.assignments[member]
                        if (other.variant, other.task, other.record) != (
                            vid,
                            task.id,
                            assignment.record,
                        ):
                            raise ValueError("inconsistent fused assignment")
                    self.absorbed.update(step.calls[1:])
                    self.tails[name] = step.calls[-1]
                    covered = tuple(source_names[c] for c in step.calls)
                scheduled = None
                crt_point = None
                original = ex.tasks[task.id].dispatched[0]
                program = None
                if convolutions and source_names[name] in convolutions:
                    crt_point, program = convolutions[source_names[name]]
                    if crt_point.task != task.id or _tir_digest(original) != task.tir:
                        raise ValueError("stale convolution task or program")
                    scheduled = _tir_digest(program)
                elif ex.deployment is not None:
                    if _tir_digest(original) != task.tir:
                        raise ValueError(f"stale input program for {task.id}")
                    ids = (
                        task.execution.cpu_ids
                        if ex.affinity_timing
                        or ex.tune_dense
                        and not task.kernel
                        and task.schedule in ("fixed", "identity")
                        else cpu_ids.get(source_names[name])
                    )
                    if ex.tune_dense and task.schedule in ("auto_tensor", "auto_llvm", "identity"):
                        from .auto_dense import deploy

                        if candidate is not None and task == candidate[0]:
                            replay = candidate[2]
                        elif assignment and assignment.record:
                            replay = replayed[assignment.record]
                        elif task.schedule == "identity":
                            replay = original
                        else:
                            raise ValueError("missing deployed schedule")
                        program = deploy(ex, task, original, ids, replay)
                    elif (ex.tune_panels or ex.affinity_timing) and task.schedule in (
                        "identity",
                        "panel",
                    ):
                        from .panel_search import panel_program

                        if candidate is not None and task == candidate[0]:
                            program = panel_program(
                                ex, task, original, ids, scheduled=candidate[2], plan=candidate[1]
                            )
                        else:
                            replay = replayed.get(assignment.record) if assignment else None
                            program = panel_program(ex, task, original, ids, scheduled=replay)
                    else:
                        program = fixed_program(ex, task, original, ids)
                    scheduled = _tir_digest(program)
                elif "crt" in task.options or residual:
                    from .crt_lower import lower

                    program = lower(ex, task, original)
                    if crt_schedules is not None and "crt" in task.options:
                        from .crt_schedule import replay

                        source = source_names[name]
                        crt_point = crt_schedules[source]
                        program = replay(ex, task, source, program, crt_point)
                    elif (
                        residual
                        and crt_schedules is not None
                        and source_names[name] in crt_schedules
                    ):
                        from .residual_space import replay as replay_residual

                        source = source_names[name]
                        crt_point = crt_schedules[source]
                        program = replay_residual(ex, task, source, crt_point, residual_providers)
                    scheduled = _tir_digest(program)
                elif choice:
                    program = replayed[choice.id]
                    scheduled = choice.program
                elif trivial:
                    # An identity trace has no transformations. Install the exact
                    # extracted module through the checked TIR replay path.
                    if task.schedule != "identity" or _tir_digest(original) != task.tir:
                        raise ValueError(f"invalid trivial control for {name}")
                    scheduled = task.tir
                elif task.use_meta_schedule:
                    if not assignment or assignment.record not in replayed:
                        raise ValueError(f"missing selected trace for {name}")
                    scheduled = plan.scheduled[assignment.record]
                # Independent of the source ID and actual constant bytes. The latter
                # are passed as operands and never substituted across occurrences.
                code = _digest("code", (task.tir, task.abi, task.kernel, task.options, scheduled))
                self.programs[code] = [original]
                if program is not None:
                    self.programs[code].append(program)
                elif scheduled:
                    self.programs[code].append(original if trivial else replayed[assignment.record])
                p = ex._primitives[vid, name]
                if (
                    p.direct != task.options.get("direct_qnn")
                    or p.fusion != task.options.get("fusion")
                    or task.canonicalize != (p.direct is None)
                ):
                    raise ValueError("stale QNN implementation policy")
                function = p.function.with_attr("flex.code", code)
                if scheduled:
                    function = function.with_attr("flex.replay", 1)
                use = Use(
                    source_names[name],
                    vid,
                    task.id,
                    assignment.record if assignment else None,
                    code,
                    covered=covered,
                    candidate=crt_point.key
                    if crt_point
                    else (choice.id if choice else (task.id if covered and not plan else None)),
                    residual=residual,
                )
                # A composite code digest is checked after joining its exclusive source calls.
                if previous is not None and (
                    previous.task != task.id or (not previous.epilogue and previous.code != code)
                ):
                    raise ValueError("stale fixed task or code")
                self.bindings[name] = (
                    function,
                    p.arguments,
                    task.layout or task.activation,
                    region.id,
                    use,
                )
                if not preflight:
                    self.required.update(
                        edge.id for edge in variants[vid].charges if edge.kind == "conversion"
                    )
        # A skip may be seen before the producer of the second input. Delay the
        # invocation until the join's original output becomes available.
        for head, tail in self.tails.items():
            if self.bindings[head][-1].residual:
                self.bindings[tail] = self.bindings.pop(head)
                self.absorbed.remove(tail)
                self.absorbed.add(head)
        self.views = {}

    def _convert(self, edge, value, before, after):
        if before == after:
            return value
        key = Conversion(edge, before, after).id
        if key not in self.required:
            raise ValueError(f"unpriced physical conversion {key}")
        if key not in self.views:
            fn = self.ex._views[key]
            code = _digest("conversion", _tir_digest(self.ex.edge_tasks[key].dispatched[0]))
            self.programs[code] = [self.ex.edge_tasks[key].dispatched[0]]
            self.views[key] = relay.Call(fn.with_attr("flex.code", code), [value])
            self.uses[self.views[key]] = Use(None, None, key, None, code)
        return self.views[key]

    def materialize(self, typed, graph, assessment):
        """Reassemble the original DAG with one shared value per produced port and view."""
        ex = self.ex
        typed, graph, assessment, source = prepare(
            typed, graph, assessment, ex.target, ex.runtime, ex.config
        )
        if ex.deployment is not None:
            assessment = ex.deployment.assess(
                assessment, ex.study.snapshot.resources, tuning=ex.tune_dense
            )
        if source != ex.source:
            raise ValueError("stale source mapping")
        self.ex.study.validate(assessment)
        if ex.deployment is not None:
            validate_weights(
                assessment,
                graph,
                self.bindings,
                {t.id: t for t in ex.study.tasks},
                placed=ex if ex.affinity_timing or ex.tune_dense else None,
            )
        main = typed["main"]
        report = assessment.report
        values = {
            edge: node for node, edge in graph.refs.items() if isinstance(node, relay.Constant)
        }
        for param in main.params:
            edge = graph.refs[param]
            if not isinstance(edge, Edge):
                raise ValueError("tuple parameters are unsupported in planned lowering")
            values[edge] = param
        absorbed = ()
        if self.patch_epilogue is not None:
            from .epilogue import fuse

            absorbed = fuse(ex, report, self.patch_epilogue, values, self.bindings, self.programs)
        formats = {}
        for call in report.occurrences:
            if call.id in absorbed or call.id in self.absorbed:
                continue
            work = report.workloads[call.workload_id]
            function, args, layout, region, use = self.bindings[call.id]
            if use.residual:
                members = {source.preserved[name] for name in use.covered}
                inputs = tuple(
                    c.arguments[0]
                    for c in report.occurrences
                    if c.id in members and c.operator == "cast"
                )
                if args != inputs or any(e in formats for e in inputs):
                    raise ValueError("stale residual operands or input layouts")
            if "crt" in self.tasks[use.task].options:
                from .crt_lower import check_operands

                check_operands(ex, self.tasks[use.task], call, graph, args)
            activation = isinstance(layout, ActivationLayout)
            data_index = layout.index if activation else 0
            inputs = []
            for index in args:
                if use.residual:
                    inputs.append(values[index])
                    continue
                if not isinstance(index, int):
                    inputs.append(index)
                    continue
                edge = call.arguments[index]
                value = values[edge]
                if (index == data_index and layout) or edge in formats:
                    original = "".join(work.inputs[index].axes)
                    if activation and index == data_index:
                        original = layout.source
                    if edge in formats:
                        source, before, producer = formats[edge]
                        if region != producer:
                            value = self._convert(edge, value, before, source)
                            before = source
                        original = original or source
                    else:
                        before = original
                    after = layout.data if index == data_index and layout else original
                    value = self._convert(edge, value, before, after)
                inputs.append(value)
            output = Edge(absorbed[-1] if use.epilogue else self.tails.get(call.id, call.id), 0)
            values[output] = relay.Call(function, inputs)
            self.uses[values[output]] = use
            if layout:
                source = layout.source if activation else work.attributes["out_layout"]
                formats[output] = (source, layout.output, region)

        def restore(edge):
            if isinstance(edge, tuple):
                return relay.Tuple([restore(part) for part in edge])
            value = values[edge]
            if edge in formats:
                original, before, _ = formats[edge]
                value = self._convert(edge, value, before, original)
            return value

        body = restore(graph.refs[main.body])
        self.expected = ordered_uses(body, self.uses)
        if self.views.keys() != self.required:
            raise ValueError("the extracted and materialized conversion sets disagree")
        typed["main"] = relay.function.FunctionWithFields(main, body=body)
        return relay.transform.InferType()(typed)


def _build(
    ex,
    plan,
    replayed,
    mod_name,
    *,
    trivial=False,
    fixed=None,
    candidate=None,
    patch_epilogue=None,
    preflight=None,
    crt_schedules=None,
    residual_providers=None,
    convolutions=None,
):
    grouped = isinstance(ex.assessment.resolution, GroupResolution)
    if grouped != (ex.deployment is not None) or (
        grouped and not isinstance(ex.deployment, CPUDeployment)
    ):
        raise ValueError("stale CPU deployment")
    if grouped and ex.independent:
        spatial = any(t.kernel and "im2col" in t.options for t in ex.study.tasks)
        if not ex.affinity_timing or spatial == ex.tune_panels or ex.call_cpu_ids:
            raise ValueError("stale placement policy")
        if any(t.options.get("affinity_timing") != ex.affinity_timing for t in ex.study.tasks):
            raise ValueError("stale placement timing")
    if ex.tune_panels or ex.affinity_timing or ex.tune_dense:
        cpus = ex.study.snapshot.resources.topology["all"]
        if not grouped:
            raise ValueError("missing CPU deployment")
        ex.deployment.verify_widths(ex.assessment.resolution, cpus)
    if (
        ex.deployment is not None
        and not (ex.tune_panels or ex.affinity_timing or ex.tune_dense)
        and (trivial or plan is not None)
    ):
        raise ValueError("grouped CPU lowering currently requires fixed assignments")
    builder = _Materializer(
        ex,
        plan,
        replayed,
        trivial=trivial,
        fixed=fixed,
        candidate=candidate,
        patch_epilogue=patch_epilogue,
        preflight=preflight,
        crt_schedules=crt_schedules,
        residual_providers=residual_providers,
        convolutions=convolutions,
    )
    config = dict(ex.config)
    targets = target.Target.canon_multi_target_and_host(ex.target, None)
    with transform.PassContext(opt_level=0, config=config):
        mod, params = prepare_lowering(
            ex._typed, {}, ex.target, ex.runtime, ex.config, plan=builder
        )
    # Conversion programs are discovered while reassembling the graph. The
    # native pass context takes a copy, so install only the complete table.
    config["relay.backend.flex_programs"] = builder.programs
    with transform.PassContext(opt_level=0, config=config):
        factory = relay.build_module._build_prepared(
            mod,
            targets,
            autotvm.utils.EmptyContext(),
            params=params,
            executor=ex.executor,
            runtime=ex.runtime,
            mod_name=mod_name,
        )
        factory.flex_manifest = audit(factory, ex, builder.expected)
        if ex.affinity_timing:
            from .affinity import check_lowered

            check_lowered(ex, factory)
        if ex.deployment is not None:
            selected = None
            if (
                ex.tune_dense
                or convolutions
                or (ex.affinity_timing and any("im2col" in t.options for t in ex.study.tasks))
            ):
                invoked = {r.task for r in factory.flex_manifest.invocations}
                selected = {t.kernel.id for t in ex.study.tasks if t.id in invoked and t.kernel}
            factory.flex_objects = ex.deployment.link_objects(
                ex.assessment.resolution, selected=selected
            )
        if fixed is not None and factory.flex_manifest != fixed:
            raise ValueError("fixed executor invocations, operands or outputs changed")
        return factory


def build_default(extraction, *, mod_name="default", replay=None, patch_epilogue=None):
    """Build a fixed baseline or replay its saved Manifest without timing records.

    Fixed assignments must still be the legal defaults in the current
    extraction. A tuned selection always requires build and its database.

    Pass an original convolution ID as patch_epilogue to execute one
    exclusive bias and signed per-axis requantization on its local register
    workers. Replay requires the same explicit opt-in.
    """
    return _build(extraction, None, {}, mod_name, fixed=replay, patch_epilogue=patch_epilogue)


def build_trivial(extraction, *, mod_name="default"):
    """Build the untuned identity control without manufacturing timing records."""
    return _build(extraction, None, {}, mod_name, trivial=True)


def build(extraction, selection, *, database=None, mod_name="default"):
    """Revalidate a complete saved selection and apply only its selected native traces."""
    from .graph import GraphSelection, replay_graph

    if isinstance(selection, GraphSelection):
        selected, plan, replayed = replay_graph(extraction, selection, database)
        return _build(selected, plan, replayed, mod_name)
    if extraction.independent:
        raise ValueError("per_call choices require a GraphSelection from select_graph")
    replayed = checked_programs(extraction, selection, database)
    return _build(extraction, selection, replayed, mod_name)


def build_panel_candidate(extraction, task_id, schedule, *, mod_name="default"):
    """Build a checked candidate before measurement, without inventing a tuning record."""
    from .panel_search import check_candidate

    task, plan = check_candidate(extraction, task_id, schedule)
    return _build(extraction, None, {}, mod_name, candidate=(task, plan, schedule.mod))
