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

"""Extract serial FLEX alternatives or guarded CPU groups from a private Relay graph."""

from collections import defaultdict
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, Optional, Tuple

import tvm
from tvm import relay
from tvm.meta_schedule import ExtractedTask
from tvm.meta_schedule.relay_integration import _extract_flex_primitives
from tvm.relay.backend import Executor, Runtime
from tvm.tir.analysis import estimate_tir_flops

from ..._schema import _Node, canonical_json
from ...target.execution import GroupResolution, plan_execution
from ...target.legality import Assessment, _checked_graph
from ..layouts import conversions
from ..model import Charge, Resources, Snapshot, Step, Study, Task, Variant, _digest
from .materialize import Primitive, conversion_primitive, finish, primitive
from .choices import Alternative, groups_for, independent_group, propagate
from .source import SourceMap, prepare
from .parallel import CPUDeployment, group_plan, placements


if TYPE_CHECKING:
    from .epilogue import PatchEpilogueOffer
    from ..space.model import Manifest


@dataclass(frozen=True)
class Link(_Node):
    """Physical uses before task grouping. Distinct from the native tuning weight."""

    region: str
    variant: str
    calls: Tuple[str, ...]
    task: str
    count: int


@dataclass(frozen=True)
class Extraction:
    """In-memory TIR, source mappings and evidence needed to reproduce a study."""

    source: SourceMap
    assessment: Assessment
    study: Study
    tasks: Mapping[str, ExtractedTask]
    edge_tasks: Mapping[str, ExtractedTask]
    _views: Mapping[str, relay.Function]
    search_tasks: Tuple[str, ...]
    links: Tuple[Link, ...]
    target: tvm.target.Target
    executor: Executor
    runtime: Runtime
    config: Mapping[str, object]
    _typed: tvm.IRModule
    _primitives: Mapping[Tuple[str, str], Primitive]
    _constants: Mapping[str, relay.Constant]
    generation: Optional["Manifest"] = None
    deployment: Optional[CPUDeployment] = None
    call_cpu_ids: Optional[Mapping[str, Tuple[int, ...]]] = None
    independent: bool = False
    tune_panels: bool = False
    tune_dense: bool = False
    # (physical task, native trace digest) -> expected scheduled program.
    llvm_admissions: Optional[Mapping[Tuple[str, str], str]] = None
    # Timing contract is also part of each placed task's digest.
    affinity_timing: Optional[str] = None
    patch_epilogues: Tuple["PatchEpilogueOffer", ...] = ()

    def constant_inputs(self, link):
        """Return physical NumPy operands for this call site, or None for runtime inputs.

        A primitive refers to original arguments by index. Resolve those references
        before generating host inputs so an offline correction sees its own filter.
        """
        if link not in self.links:
            raise ValueError("foreign extraction link")
        live = self.source.preserved[link.calls[0]]
        task = next(t for t in self.study.tasks if t.id == link.task)
        return self._constant_operands(link.variant, live, task)

    def _constant_operands(self, variant, live, task):
        """Resolve an original or newly composed deployment variant."""
        call = next(c for c in self.assessment.report.occurrences if c.id == live)
        args = []
        for arg in self._primitives[variant, live].arguments:
            if isinstance(arg, relay.Constant):
                args.append(arg.data.numpy())
                continue
            const = self._constants.get(call.arguments[arg].source)
            value = const.data.numpy() if const is not None else None
            if value is not None and arg == 0 and task.layout:
                original = self.assessment.report.workloads[call.workload_id].attributes[
                    "data_layout"
                ]
                order = tuple(original.index(c) for c in task.layout.data)
                value = value.transpose(order).copy()
            args.append(value)
        return tuple(args)


def _tir_digest(mod):
    # Compare structural equality as well before sharing or replaying a record.
    return _digest("tir", mod.script(show_meta=True))


def _abi(target, executor, runtime):
    """Runtime.__str__ omits options such as CRT system-lib."""

    def describe(item):
        return {"name": str(item.name), "attrs": {str(k): str(v) for k, v in item.attrs.items()}}

    return canonical_json(
        {
            "executor": describe(executor),
            "runtime": describe(runtime),
            "host": str(target.host) if target.host is not None else None,
            "keys": tuple(map(str, target.keys)),
        }
    )


def _bind(
    assessment,
    occurrence,
    native,
    expr,
    impl,
    mode,
    abi,
    numerical,
    proof,
    config,
    resources,
    cpu_ids,
    patch=None,
    members=None,
):
    kernel = patch.kernel if patch else impl.kernel
    grouped = isinstance(assessment.resolution, GroupResolution)
    options = dict(config, physical_workload=expr.physical) if impl.layout else dict(config)
    if expr.fusion:
        options["fusion"] = expr.fusion
    if expr.direct:
        options["direct_qnn"] = expr.direct
    scratch = private = 0
    if impl.im2col is not None:
        from .spatial import check_initializer

        check_initializer(native.dispatched[0], fused=bool(expr.fusion))
        options["im2col"] = impl.im2col.to_dict()
        scratch, private = impl.im2col.scratch(assessment.report.workloads[occurrence.workload_id])
    execution = None
    if impl.residual:
        from .residual import bind

        execution = bind(assessment.resolution, resources, impl.residual)
        options["crt_residual"] = impl.residual.to_dict()
    if impl.crt:
        from .crt import bind, contract

        work = assessment.report.workloads[occurrence.workload_id]
        execution, private = bind(assessment.resolution, resources, work, impl.crt)
        kernel = impl.crt.kernel
        options["crt"] = impl.crt.to_dict()
        options["crt_plan"] = contract(assessment.resolution, work, impl.crt)[0].summary()
        if impl.crt.lane_epilogue and not expr.fusion:
            raise ValueError("lane requantization requires a fused QNN contraction")
        if expr.fusion:
            from .crt_lower import rescale

            _, policy = rescale(native.dispatched[0], work, impl.crt, expr.fusion, expr.arguments)
            if policy:
                options["q31"] = policy
    if patch:
        from ..layouts import physical_workload
        from .patch_panel import _entry, fixed_gather, scratch as panel_scratch

        entry, panel = _entry(assessment.resolution, kernel)
        work = assessment.report.workloads[occurrence.workload_id]
        if impl.layout:
            work = physical_workload(work, impl.layout)
        scratch, private = panel_scratch(work, impl.im2col, panel, fused=bool(expr.fusion))
        version = fixed_gather(entry, work, impl.im2col)
        if version:
            options["patch_gather"] = version
    if grouped:
        if mode == "auto_llvm":
            from .auto_dense import ordinary_plan

            execution = ordinary_plan(assessment.resolution, resources, cpu_ids)
        else:
            execution = group_plan(assessment.resolution, resources, kernel, cpu_ids)
        if "affinity_timing" in options:
            work = assessment.report.workloads[occurrence.workload_id]
            if work.op in ("cast", "transpose") or (
                options.get("spatial_graph") and work.op != "conv2d"
            ):
                options["caller_only"] = True
        if patch and scratch + private * execution.threads > resources.scratch_bytes:
            raise ValueError("insufficient scratch for gathered patches")
        placed_default = (
            mode == "fixed"
            and impl.kernel is not None
            and (
                "affinity_timing" in options
                or (
                    "dense_search" in options
                    and assessment.resolution.profile.catalog.get(kernel).is_panel
                )
            )
        )
        auto_panel = (
            mode == "auto_tensor" and assessment.resolution.profile.catalog.get(kernel).is_panel
        )
        if mode in ("panel", "identity") or placed_default or auto_panel:
            from ...intrin.native import panel_for

            state = assessment.resolution
            if mode == "identity":
                execution = group_plan(state, resources, kernel, execution.cpu_ids[:1])
            else:
                entry = state.profile.catalog.get(kernel)
                panel = panel_for(entry)
                if panel.pack_symbol:
                    fn = native.dispatched[0]["main"]
                    k = int(fn.buffer_map[fn.params[0]].shape[1])
                    span = k * panel.m
                    limit = resources.scratch_bytes // execution.threads
                    private = (
                        entry.options.row_group if placed_default else min(8, limit // span)
                    ) * span
                    if private < span or private > limit:
                        raise ValueError("insufficient panel scratch")
    elif impl.im2col and impl.im2col.workers > 1:
        execution = plan_execution(assessment.resolution, threads=impl.im2col.workers)
    task = Task.bind(
        assessment,
        "pending",
        members or (occurrence.id,),
        tir=_tir_digest(native.dispatched[0]),
        compute=str(native.task_name),
        schedule=mode,
        abi=abi,
        space=mode,
        numerical=numerical,
        equality="structural",
        kernel_id=kernel,
        execution=execution,
        resources=None if execution else resources,
        packing=expr.packing,
        reuse_proof=proof,
        use_meta_schedule=mode != "fixed",
        disable_qnn_legalize=_LEGALIZE in config,
        options=options,
        scratch_bytes=scratch,
        private_bytes=private,
        layout=impl.layout,
        activation=impl.activation,
        canonicalize=expr.direct is None,
    )
    return replace(task, id=f"{kernel or 'scalar'}.{mode}.{task.digest[:16]}")


_ROUNDING = "tir.tflite_double_rounding"
_USMP = "tir.usmp.algorithm"
_LEGALIZE = "relay.qnn.disable_legalize_ops"
_QNN_OPS = ("qnn.dense", "qnn.conv2d")


def _pool(groups, independent, state, resources, executor, target, config):
    """Only whole, homogeneous native thread pools can run these host trials."""
    workers = {
        impl.im2col.workers
        for group in groups
        for alternative in group.alternatives
        for impl in alternative.implementations
        if impl.im2col and impl.im2col.workers > 1
    }
    if any(
        impl.crt or impl.residual
        for group in groups
        for opt in group.alternatives
        for impl in opt.implementations
    ):
        from .crt import check_pool

        if workers:
            raise ValueError("CRT contractions cannot use a native thread pool")
        return check_pool(state, resources, executor, target, config, independent)
    if not workers:
        if state.threads != 1:
            raise ValueError(
                "FLEX planned lowering requires a serial target or verified deployment"
            )
        return
    core = state.profile.core
    if (
        not independent
        or executor.name != "graph"
        or state.runtime.mode != "cpp"
        or state.runtime.threading != "thread_pool"
        or core.isa.arch != "native"
        or core.groups
        or core.cpu_ids is not None
        or resources.pinning
        or resources.topology
        or workers != {state.threads}
        or resources.workers != state.threads
        or target.kind.name not in ("c", "llvm")
    ):
        raise ValueError("local im2col workers require the whole unpinned native graph thread pool")
    if target.kind.name == "c":
        config["tir.aot_preserve_parallel_for"] = True


def _policy(mod, pass_config, disable_qnn_legalize):
    """Make numerical options explicit for both canonicalization and final codegen."""
    supplied = dict(pass_config or {})
    if set(supplied) - {_ROUNDING, _LEGALIZE, _USMP}:
        raise ValueError("unsupported pass configuration for planned lowering")
    if _ROUNDING in supplied and not isinstance(supplied[_ROUNDING], bool):
        raise ValueError(f"{_ROUNDING} must be a boolean")
    current = tvm.transform.PassContext.current().config
    config = {}
    if _USMP in supplied:
        if supplied[_USMP] not in ("greedy_by_size", "greedy_by_conflicts", "hill_climb"):
            raise ValueError("unknown USMP memory planner")
        config[_USMP] = supplied[_USMP]
        config["tir.usmp.enable"] = True
    if mod.get_attr(_ROUNDING) and _ROUNDING in supplied and not supplied[_ROUNDING]:
        raise ValueError("cannot disable required TFLite double rounding")
    if mod.get_attr(_ROUNDING) or supplied.get(_ROUNDING, current.get(_ROUNDING)):
        config[_ROUNDING] = True
    disabled = supplied.get(_LEGALIZE, current.get(_LEGALIZE, ()))
    if not isinstance(disabled, (tuple, list, tvm.ir.Array)) or (
        disabled and set(disabled) != set(_QNN_OPS)
    ):
        raise ValueError("planned QNN legalization must cover dense and conv2d together")
    if disable_qnn_legalize is not None:
        if not isinstance(disable_qnn_legalize, bool):
            raise ValueError("disable_qnn_legalize must be a boolean")
        if _LEGALIZE in supplied and bool(disabled) != disable_qnn_legalize:
            raise ValueError("conflicting QNN legalization settings")
        disabled = disable_qnn_legalize
    if disabled:
        config[_LEGALIZE] = _QNN_OPS
    return config


def _infer_one(item):
    """Infer a self-contained primitive independently of its siblings."""
    fn = item.function
    # A Sequential at opt_level=0 would silently skip the two QNN passes.
    if item.direct or isinstance(fn.body, relay.Call) and str(fn.body.op.name).startswith("qnn."):
        mod = relay.transform.InferType()(tvm.IRModule({"main": fn}))
        legalized = relay.transform.InferType()(relay.qnn.transform.Legalize()(mod))
        if item.direct:
            if not tvm.ir.structural_equal(mod["main"], legalized["main"]):
                raise ValueError("target legalization invalidated the direct QNN reduction")
            fn = legalized["main"]
        else:
            expr = legalized["main"].body
            if isinstance(expr, relay.Call) and expr.op.name == "qnn.conv2d":
                kernel = str(expr.attrs.kernel_layout)
                if kernel not in ("OIHW", "HWOI", "HWIO", "OHWI"):
                    raise ValueError(f"canonical qnn.conv2d cannot represent {kernel} weights")
            canonical = relay.qnn.transform.CanonicalizeOps()(legalized)
            fn = relay.transform.FoldConstant()(canonical)["main"]
    prepared = finish(item, fn)
    # Match the build prefix, including redundant casts. SimplifyExpr can
    # revisit the whole module for each function. These are closed Relay
    # functions, so the extra work on unrelated alternatives is unnecessary.
    typed = relay.transform.InferType()(tvm.IRModule({"main": prepared.function}))
    typed = relay.transform.SimplifyExpr()(typed)
    typed = relay.transform.InferType()(typed)
    return replace(prepared, function=typed["main"])


def _infer(primitives):
    return [_infer_one(item) for item in primitives]


def _lower(bodies, target, config, joins=None):
    if not bodies:
        return {}
    with target, tvm.transform.PassContext(opt_level=0, config=dict(config)):
        typed = dict(zip(bodies, _infer(bodies.values())))
        if joins:
            from .fusion import compose

            for key, (pieces, calls, info, members) in joins.items():
                parts = [typed[p] for p in pieces]
                if info["kind"] == "signed_residual":
                    from .residual import compose as compose_residual

                    typed[key] = compose_residual(parts, calls, info, members)
                else:
                    typed[key] = compose(parts, calls, info)
    extracted = _extract_flex_primitives([p.function for p in typed.values()], target, config)
    if len(extracted) != len(typed):
        raise ValueError("incomplete FLEX extraction")
    return dict(zip(typed, zip(typed.values(), extracted)))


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
    disable_qnn_legalize=None,
    groups=(),
    per_call=None,
    conversion_us=None,
    desired_layout=None,
    resources=None,
    deployment=None,
    call_cpu_ids=None,
    tune_panels=False,
    tune_dense=False,
    patch_panels=None,
    patch_epilogues=False,
    affinity_timing=None,
):
    """Extract unscheduled modules and source mappings without running a tuner.

    Set tune_dense=True for a verified native CPU deployment of signed INT8
    dense calls. Discover the eligible update, complete-panel and ordinary
    LLVM tasks automatically. Constant packing is bound to the task. This
    option has its own checked candidate builder and database replay path.

    A Group supplies complete alternatives for its calls. Remaining calls
    receive automatic one-call regions. Alternatively, per_call maps original
    IDs to independent implementations in addition to the direct baseline.
    Use select_graph for this mode, providing boundary costs at selection.
    For parallel local patches use the full unpinned native thread pool.
    For C/AOT and an explicit CRT pool use Implementation(crt=CRTContraction(...))
    with per_call. Launch counts 0, 1 and 2 mean caller, one task and a pinned pair.
    For fixed C/AOT replay, merge crt_residual_menu(report) into per_call to
    offer closed signed ADD joins. These steps can span other producers.
    Use build_crt_candidate with the chosen task repeated across each join.
    Call GraphSelection.check_runtime on the executing thread before launch.
    Conversion prices for fixed groups may be a fixed
    duration in microseconds or a mapping by Conversion.id. Unpriced work
    is unmeasured. The returned search filter never drops a required step.
    disable_qnn_legalize controls target legalization of dense and conv2d
    together. Canonicalize unless the individual contraction requests
    Implementation(qnn="direct"). By default inherit the
    surrounding rounding and legalization flags in a private pass context.

    Set tune_panels=True to expose checked native schedules alongside the
    selected fixed program and a serial identity on its packed operands.
    For a fixed spatial deployment, patch_panels maps preserved call IDs
    to PatchPanel descriptors. Unmapped calls keep their own default.

    Optional Resources bind every task to the same deployment topology.
    The caller must implement the declared pinning before executing a
    serial factory. A CPUDeployment explicitly opts into fixed, guarded
    CPU groups. It requires a verified topology and does not create search
    tasks or timing records. Link the selected factory.flex_objects at
    export. Call run_grouped for synchronous Python graph execution or
    reset the native CPU pool on every exit path.

    With a deployment, call_cpu_ids can map preserved source call IDs
    (before constant folding) to ordered subsets of their eligible CPUs.
    Omitted calls use the family default. Scalar calls use a single CPU.
    Placement is part of task identity and checked again on replay.

    For a deployed dense chain, use per_call with tune_panels=True and
    Implementation(kernel, cpu_ids=...). For a chain of spatial convolutions
    use fixed Implementation(patch=PatchPanel(...), cpu_ids=...) choices in
    per_call, with tune_panels=False. Set affinity_timing to "separate"
    for operator bodies timed after binding or "inclusive" for observations timed with
    a specific incoming binding. Both require a measured final pool reset.

    Fixed spatial assignments can also span a graph starting with a convolution.
    Use inclusive timing and build_spatial_candidate or build_convolution_candidate.
    Set patch_epilogues=True to retain each placed patch and also offer every legal
    bias and signed per-axis requantization chain. Inspect Extraction.patch_epilogues
    for the admitted task or a rejection reason per implementation. Explicit
    Implementation(patch=..., fuse="bias_requantize") requests fail if invalid.
    Other supported operations execute their default serial program on the common
    caller. Their inputs and the exact executor order are checked during lowering.
    Measured placement selection remains restricted to linear chains.
    """
    target = target if isinstance(target, tvm.target.Target) else tvm.target.Target(target)
    if target.device_name != "flex_cpu":
        raise ValueError("planned extraction requires -device=flex_cpu")
    runtime = runtime or mod.get_attr("runtime") or Runtime("cpp")
    executor = executor or mod.get_attr("executor") or Executor("graph")
    config = _policy(mod, pass_config, disable_qnn_legalize)
    if _USMP in config and (
        runtime.name != "crt" or executor.name != "aot" or target.kind.name != "c"
    ):
        raise ValueError("a planned USMP memory planner requires C/AOT and CRT")
    with tvm.transform.PassContext(opt_level=0, config=config):
        original, graph, a = _checked_graph(mod, params, target, runtime, config)
        _, graph, a, source = prepare(original, graph, a, target, runtime, config)
    groups = tuple(groups)
    if per_call is not None:
        if groups or conversion_us is not None:
            raise ValueError("per_call needs independent choices and costs at graph selection")
        groups = (independent_group(source, per_call),)
    placed = deployment is not None and per_call is not None
    spatial = any(
        impl.patch for group in groups for opt in group.alternatives for impl in opt.implementations
    )
    if type(patch_epilogues) is not bool or (patch_epilogues and not spatial):
        raise ValueError("patch_epilogues requires a placed spatial extraction")
    if spatial and not placed:
        raise ValueError("spatial patch choices require per_call and a CPU deployment")
    if placed:
        if any(
            impl.crt or impl.residual
            for group in groups
            for opt in group.alternatives
            for impl in opt.implementations
        ):
            raise ValueError("CRT contractions cannot use CPUDeployment")
        if spatial == tune_panels or patch_panels is not None:
            raise ValueError("choose either dense panel search or fixed per_call patch panels")
        if call_cpu_ids is not None:
            raise ValueError("use Implementation.cpu_ids instead of call_cpu_ids for per_call")
        if affinity_timing not in ("separate", "inclusive"):
            raise ValueError("set affinity_timing to separate or inclusive for a placed graph")
    elif affinity_timing is not None or any(
        impl.cpu_ids is not None
        for group in groups
        for alternative in group.alternatives
        for impl in alternative.implementations
    ):
        raise ValueError("per-implementation placement requires per_call and a CPU deployment")
    if (
        type(tune_dense) is not bool
        or tune_dense
        and (deployment is None or tune_panels or per_call is not None or groups or patch_panels)
    ):
        raise ValueError("dense search needs automatic groups and a CPU deployment")
    if type(tune_panels) is not bool or (tune_panels and deployment is None):
        raise ValueError("panel search requires a verified CPU deployment")
    from .patch_panel import requests, implementation

    patches = requests(source, patch_panels, deployment, tune_panels)
    call_cpu_ids = placements(call_cpu_ids, source, deployment)
    if resources is None:
        resources = Resources(a.resolution.runtime.mode, 1, 0)
    if deployment is not None:
        if (
            not isinstance(deployment, CPUDeployment)
            or executor.name != "graph"
            or (groups and not placed)
        ):
            raise ValueError("CPU deployment requires a fixed graph with automatic groups")
        a = deployment.assess(a, resources, tuning=tune_dense)
        if tune_panels or tune_dense or patches or spatial:
            deployment.verify_widths(a.resolution, resources.topology["all"])
    else:
        _pool(groups, per_call is not None, a.resolution, resources, executor, target, config)
    snap = Snapshot.capture(
        a,
        compiler=str(tvm.support.libinfo()["GIT_COMMIT_HASH"]),
        toolchain=toolchain,
        protocol=protocol,
        resources=resources,
    )
    names = {live: name for name, live in source.preserved.items()}
    specs = list(groups_for(a, tuple(source.translate(groups)), numerical, desired_layout, names))
    bindings = {}
    epilogues = {}
    spatial_graph = False
    if placed:
        from .affinity import check_placement

        spatial_graph = check_placement(a, specs, resources, spatial=spatial)
        if spatial_graph and affinity_timing != "inclusive":
            raise ValueError("fixed spatial graphs require inclusive affinity timing")
        if spatial:
            from .patch_panel import resolve_columns

            from .epilogue import expand

            specs, epilogues = expand(a, resources, specs, source, graph, config, patch_epilogues)
            specs, bindings = resolve_columns(a.resolution, resources, specs)
    elif tune_dense:
        from .auto_dense import alternatives

        specs = alternatives(a, specs, names, resources, call_cpu_ids)
    elif deployment is not None:
        selected = []
        for r, choices in specs:
            (default,) = (opt for opt in choices if opt.control == "default")
            call = names[r.calls[0]]
            if call in patches:
                default = implementation(
                    a.resolution, resources, patches[call], call_cpu_ids.get(call)
                )
            variants = [default]
            if tune_panels:
                (impl,) = default.implementations
                if (
                    impl.kernel is None
                    or not a.resolution.profile.catalog.get(impl.kernel).is_panel
                ):
                    raise ValueError("panel search requires a selected native panel at every call")
                variants.extend(
                    (
                        Alternative("trivial", default.implementations),
                        Alternative("panel", default.implementations),
                    )
                )
            selected.append((r, tuple(variants)))
        specs = selected
    # Even if two different original graphs normalize to identical primitives,
    # their observational assumptions remain bound to the source they came from.
    if config.get("tir.aot_require_parallel_num_tasks"):
        from .crt import stack_threshold

        config["tir.max_stack_alloca"] = stack_threshold(a.report, specs, resources, a.resolution)
    options_for_task = dict(config)
    if tune_dense:
        options_for_task["dense_search"] = "native-v1"
    if placed:
        options_for_task["affinity_timing"] = affinity_timing
        if spatial_graph:
            options_for_task["spatial_graph"] = "serial-companions-v1"
    if source.folded:
        options_for_task["original_source"] = source.digest
    calls = {
        ref.source: c
        for c, ref in graph.refs.items()
        if isinstance(c, relay.Call) and hasattr(ref, "source")
    }
    occurrences = {c.id: c for c in a.report.occurrences}
    if set(calls) != set(occurrences):
        raise ValueError("planned lowering needs a unique tensor output for each source call")
    specs = propagate(a.report, specs)
    from .fusion import segments

    bodies, constants, joins, columns = {}, {}, {}, {}
    with tvm.transform.PassContext(opt_level=0, config=config):
        for region, options in specs:
            for opt in options:
                pieces = {}
                for name, impl in zip(region.calls, opt.implementations):
                    if impl.residual:
                        impl = replace(impl, residual=None)
                    if impl.fuse:
                        impl = replace(impl, fuse=None)
                    key = (name, impl.compute_key)
                    pieces[name] = key
                    if key not in bodies:
                        bodies[key] = primitive(
                            calls[name],
                            occurrences[name],
                            a,
                            graph,
                            constants,
                            impl,
                            target,
                            runtime,
                            config,
                        )
                column = tuple(segments(a.report, region, opt, occurrences, calls))
                columns[region.id, opt.id] = column
                for members, impl, info in column:
                    if info:
                        key = (members[0], impl.compute_key)
                        joins[key] = (
                            tuple(pieces[n] for n in members),
                            tuple(calls[n] for n in members),
                            info,
                            tuple(occurrences[n] for n in members),
                        )
        components = _lower(bodies, target, config, joins)
    abi = _abi(target, executor, runtime)
    variants = []
    tasks = {}
    programs = {}
    primitives = {}
    sites = defaultdict(set)
    links = []
    search = set()
    edges = {}
    for region, options in specs:
        for opt in options:
            vid = f"{region.id}.{opt.id}"
            steps = []
            for members, impl, _ in columns[region.id, opt.id]:
                name = members[0]
                p, native = components[name, impl.compute_key]
                mode = opt.mode(impl)
                patch, ids = bindings.get(
                    (opt.id, name),
                    (patches.get(names[name]), impl.cpu_ids or call_cpu_ids.get(names[name])),
                )
                if tune_dense and not opt.control:
                    mode = "auto_tensor" if impl.kernel else "auto_llvm"
                if tune_dense and not impl.kernel and opt.control:
                    ids = (ids or resources.topology["all"])[:1]
                if (tune_panels or spatial) and not opt.control:
                    mode = "panel" if impl.kernel else "fixed"
                t = _bind(
                    a,
                    occurrences[name],
                    native,
                    p,
                    impl,
                    mode,
                    abi,
                    numerical,
                    reuse_proof,
                    options_for_task,
                    resources,
                    ids,
                    patch,
                    members=members,
                )
                if tasks.setdefault(t.id, t) != t or not tvm.ir.structural_equal(
                    programs.setdefault(t.id, native).dispatched[0], native.dispatched[0]
                ):
                    raise ValueError(f"task collision for {t.id}")
                if patch and p.fusion:
                    key = (opt.id, name)
                    epilogues[key] = replace(epilogues[key], task=t.id)
                steps.append(Step(t.id, members))
                primitives[vid, name] = p
                sites[t.id].add(name)
                links.append(Link(region.id, vid, tuple(names[n] for n in members), t.id, 1))
            variant = Variant(vid, region.id, region.interface, steps, opt.priority, opt.control)
            required = conversions(a, region, variant, tasks.values())
            charges = []
            for edge in required:
                edges[edge.id] = edge
                cost = (
                    conversion_us.get(edge.id)
                    if isinstance(conversion_us, Mapping)
                    else conversion_us
                )
                charges.append(Charge(edge.id, "conversion", cost))
            variants.append(replace(variant, charges=charges))
            if not opt.control:
                # The cutoff belongs to the complete alternative, including tiny components.
                flops = sum(estimate_tir_flops(programs[s.task].dispatched[0]) for s in steps)
                if include_simple_tasks or flops >= 100:
                    search.update(s.task for s in steps if tasks[s.task].use_meta_schedule)
    if isinstance(conversion_us, Mapping) and set(conversion_us) - edges.keys():
        raise ValueError("cost for an unknown conversion")
    study = Study(snap, [r for r, _ in specs], tuple(tasks.values()), variants)
    study.validate(a)
    native_tasks = {
        key: ExtractedTask(
            key, v.mod, target, v.dispatched, len(sites[key]), group=tasks[key].compute
        )
        for key, v in programs.items()
    }
    if per_call is not None:
        from .routing import possible_views

        edges.update(possible_views(a.report, study))
    edge_bodies = {key: conversion_primitive(a.report, edge) for key, edge in edges.items()}
    lowered_edges = _lower(edge_bodies, target, config)
    return Extraction(
        source=source,
        independent=per_call is not None,
        patch_epilogues=tuple(epilogues.values()),
        affinity_timing=affinity_timing,
        deployment=deployment,
        tune_panels=tune_panels,
        tune_dense=tune_dense,
        call_cpu_ids=call_cpu_ids,
        assessment=a,
        study=study,
        tasks=MappingProxyType(native_tasks),
        edge_tasks=MappingProxyType({key: v[1] for key, v in lowered_edges.items()}),
        search_tasks=tuple(sorted(search)),
        links=tuple(links),
        target=target,
        executor=executor,
        runtime=runtime,
        config=MappingProxyType(config),
        _typed=original,
        _primitives=MappingProxyType(primitives),
        _constants=MappingProxyType(
            {
                edge.source: expr
                for expr, edge in graph.refs.items()
                if isinstance(expr, relay.Constant)
            }
        ),
        _views=MappingProxyType({key: v[0].function for key, v in lowered_edges.items()}),
    )
