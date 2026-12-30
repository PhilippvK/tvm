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

"""Deployment-aware intrinsic tiling. Keep sampled loops in the executable program."""
from dataclasses import dataclass

import tvm
from tvm import tir, meta_schedule as ms
from tvm.meta_schedule.postproc import PyPostproc
from tvm.meta_schedule.utils import derived_object

from ...intrin.native import panel_for
from ...intrin.panel_tensor import register_panel
from ...intrin.tensorize import register
from ..space.blocks import check_kernel
from .extraction import _tir_digest

BLOCK = "flex_packed_dense"
AUTO = "meta_schedule.auto_tensorize"
PLAN = "flex.spatial_plan"
STRUCTURES = ("SSRSRS", "SSRS", "SSSRSRS")


def contraction(mod, entry):
    """Prove the only eligible init, axes and complete K before blockization.

    In v0.18 Tensorize does not compare the init lifted to the enclosing block.
    Never rely on the inner match alone for a kernel that overwrites C.
    """
    sch = tir.Schedule(mod)
    block = sch.get(sch.get_block(BLOCK))
    init = block.init
    if not (
        isinstance(init, tir.BufferStore)
        and isinstance(init.value, tir.IntImm)
        and int(init.value) == 0
        and len(block.writes) == 1
        and init.buffer.same_as(block.writes[0].buffer)
        and isinstance(block.body, tir.BufferStore)
        and block.body.buffer.same_as(init.buffer)
        and tvm.ir.structural_equal(init.indices, block.body.indices)
    ):
        raise ValueError("dense reduction must initialize its output from zero")
    if len(block.iter_vars) != 3 or [i.iter_type for i in block.iter_vars] != [0, 0, 2]:
        raise ValueError("expected two spatial axes and one reduction")
    m, n, k = (int(i.dom.extent) for i in block.iter_vars)
    op = entry.instruction.op
    if (
        not entry.native
        or min(m, n, k) < 1
        or m % op.m
        or n % op.n
        or not entry.accepts_reduction(k)
    ):
        raise ValueError("a dense kernel requires complete aligned tiles")
    return m, n, k


@dataclass(frozen=True)
class _Plan:
    entry: object
    name: str
    workers: int
    k: int
    max_rows: int
    artifact: object = None


def _spec(ex, task):
    state = ex.assessment.resolution
    if not task.kernel or ex.deployment is None or task.packing != "NK-nk":
        raise ValueError("expected a deployed packed dense")
    mod = ex.tasks[task.id].dispatched[0]
    entry = state.profile.catalog.get(task.kernel.id)
    if entry.digest != task.kernel.digest or _tir_digest(mod) != task.tir:
        raise ValueError("stale dense task")
    workers = task.execution.threads
    sch = tir.Schedule(mod)
    check_kernel(sch.get(sch.get_block(BLOCK)), entry, state)
    m, n, k = contraction(mod, entry)
    op = entry.instruction.op
    if (m // op.m) * (n // op.n) % workers:
        raise ValueError("uneven complete tiles for the worker group")
    if entry.is_panel:
        panel = panel_for(entry)
        rows = min(8, m // op.m)
        if panel.pack_symbol:
            rows = min(rows, ex.study.snapshot.resources.scratch_bytes // (workers * k * op.m))
        if not rows:
            raise ValueError("insufficient scratch for a full reduction")
        return _Plan(entry, register_panel(entry, k), workers, k, rows)
    binding = register(state, entry.id, embed_import=False)
    return _Plan(entry, binding.name, workers, k, 1, binding.artifact)


def _spatial(spec, flags):
    """Blockize a whole reduction, then sample only disjoint spatial loops.

    MLTWithIntrin requires variable-only description indices. The packed
    reduction indexes its B tile by both r//step and r%step. Keep them intact.
    """
    op = spec.entry.instruction.op

    def make(sch):
        block = sch.get_block(BLOCK)
        i, j, r = sch.get_loops(block)
        mo, mi = sch.split(i, [None, op.m])
        no, ni = sch.split(j, [None, op.n])
        sch.reorder(mo, no, mi, ni, r)
        outer = sch.blockize(mi, preserve_unit_iters=False)
        sch.annotate(outer, AUTO, spec.name)
        sch.annotate(outer, PLAN, flags)
        mx = sch.sample_perfect_tile(mo, n=2, max_innermost_factor=spec.max_rows)
        nx = sch.sample_perfect_tile(no, n=3, max_innermost_factor=16)
        sch.split(mo, mx)
        sch.split(no, nx)
        return sch

    return ms.space_generator.ScheduleFn(make, sch_rules=[], postprocs=[], mutator_probs={})


def _size(sch, loop):
    return int(sch.get(loop).extent)


def _workers(sch, loops, count, cyclic=False):
    work = sch.fuse(*loops)
    if _size(sch, work) % count:
        raise ValueError("incomplete worker partition")
    if cyclic:
        chunk, worker = sch.split(work, [None, count])
        sch.reorder(worker, chunk)
    else:
        worker, chunk = sch.split(work, [count, None])
    sch.parallel(worker)
    return worker, chunk


def _panel(sch, block, spec):
    mo, row, part, cb, col = sch.get_loops(block)
    flags = int(sch.get(block).annotations[PLAN])
    if not 0 <= flags < 8 or _size(sch, row) > spec.max_rows:
        raise ValueError("invalid panel grouping or storage")
    sch.unannotate(block, PLAN)
    aligned = (row, col) if flags & 1 else (col, row)
    sch.reorder(mo, part, cb, *aligned)
    _, chunk = _workers(sch, (mo, part), spec.workers, flags & 2)
    if flags & 4:
        sch.unroll(col)
    if spec.entry.native.pack_symbol:
        cache = sch.cache_read(block, 0, "global")
        sch.compute_at(cache, chunk, preserve_unit_loops=True)
        a, b = sch.get_loops(cache)[-2:]
        m = spec.entry.instruction.op.m
        if _size(sch, a) != m * _size(sch, row) or _size(sch, b) != spec.k:
            raise ValueError("packing must cover just the private row group")
        _, tile = sch.split(a, [None, m])
        sch.tensorize(tile, spec.name + "_pack", preserve_unit_iters=False)
    sch.tensorize(block, spec.name, preserve_unit_iters=False)


def _update(sch, block, spec):
    inner = sch.get(sch.get_block(BLOCK))
    structure = str(inner.annotations.get("meta_schedule.tiling_structure", ""))
    if structure not in STRUCTURES:
        raise ValueError("missing MLT annotation")
    loops = sch.get_loops(block)
    pos = 2 * structure.index("R")
    reduce = loops[pos]
    worker, _ = _workers(sch, loops[:pos], spec.workers)
    sch.decompose_reduction(block, reduce)
    sch.tensorize(block, spec.name)
    # Keep one import outside the loops. Deployment still verifies the call and payload.
    sch.annotate(worker, "pragma_" + spec.artifact.pragma, spec.artifact.payload)


def _finish(sch, spec):
    block = sch.get_block(BLOCK + "_o")
    if str(sch.get(block).annotations.get(AUTO, "")) != spec.name:
        raise ValueError("missing or incorrect tensorization owner")
    sch.unannotate(block, AUTO)
    if spec.entry.is_panel:
        _panel(sch, block, spec)
    else:
        _update(sch, block, spec)


@derived_object
class _Strict(PyPostproc):
    """A missing MLT match or failed rewrite must not be timed as tensorized."""

    def __init__(self, spec):
        self.spec = spec

    def _initialize_with_tune_context(self, context):
        pass

    def apply(self, sch):
        try:
            _finish(sch, self.spec)
            return True
        except (ValueError, tvm.error.TVMError):
            return False

    def __str__(self):
        # EvolutionarySearch may stringify a C++-owned clone after its
        # temporary Python wrapper (used by the default formatter) has died.
        return f"DenseTensorize({self.spec.name})"

    def clone(self):
        return _Strict(self.spec)


def dense_context(extraction, task_id, *, seed=1, search_strategy=None):
    """Use one native generator union and shared postprocessor for a physical task."""
    task = next(t for t in extraction.study.tasks if t.id == task_id)
    if task.schedule == "auto_llvm" and extraction.tune_dense and not task.kernel:
        return ms.TuneContext(
            mod=extraction.tasks[task_id].dispatched[0],
            target=extraction.target,
            task_name=task_id,
            rand_state=seed,
            num_threads=1,
            search_strategy=search_strategy,
            space_generator=ms.space_generator.PostOrderApply(
                sch_rules="llvm", postprocs="llvm", mutator_probs="llvm"
            ),
        )
    spec = _spec(extraction, task)
    if spec.entry.is_panel:
        children = [_spatial(spec, i) for i in range(8)]
    else:
        children = [
            ms.space_generator.PostOrderApply(
                sch_rules=[
                    ms.schedule_rule.MultiLevelTilingWithIntrin(
                        spec.name, structure, max_innermost_factor=64
                    )
                ],
                postprocs=[],
                mutator_probs={},
            )
            for structure in STRUCTURES
        ]
    return ms.TuneContext(
        mod=extraction.tasks[task_id].dispatched[0],
        target=extraction.target,
        task_name=task_id,
        rand_state=seed,
        num_threads=1,
        search_strategy=search_strategy,
        space_generator=ms.space_generator.SpaceGeneratorUnion(
            children,
            sch_rules=[],
            postprocs=[_Strict(spec)],
            mutator_probs={ms.mutator.MutateTileSize(): 1.0},
        ),
    )


def ordinary_plan(state, resources, cpus):
    """The ordinary LLVM task may parallelize over a verified deployment."""
    from ...target import plan_execution

    ids = tuple(resources.topology["all"][: state.threads]) if cpus is None else tuple(cpus)
    return plan_execution(
        state,
        cpu_ids=ids,
        parallel=True,
        topology=resources.topology,
        pinning_supported=resources.pinning,
    )


def alternatives(assessment, specs, names, resources, placements):
    """Start from ordinary FLEX eligibility, respecting each call's worker budget."""
    from .parallel import group_plan
    from .choices import Alternative, Implementation

    state = assessment.resolution
    layers = {l.occurrence_id: l for l in assessment.layers}
    result = []
    for region, choices in specs:
        (name,) = region.calls
        work = assessment.report.workloads[layers[name].workload_id]
        if (
            work.op != "dense"
            or work.quantization
            or tuple(x.dtype for x in (*work.inputs, *work.outputs)) != ("int8", "int8", "int32")
            or any(len(x.shape) != 2 for x in (*work.inputs, *work.outputs))
        ):
            raise ValueError("deployed dense search requires static signed INT8 dense calls")
        cpus = placements.get(names[name])
        ordinary_plan(state, resources, cpus)
        m, k = map(int, work.inputs[0].shape)
        n = int(work.outputs[0].shape[-1])
        legal = []
        fixed = set()
        for variant in choices:
            (impl,) = variant.implementations
            if variant.control or not impl.kernel:
                continue
            entry = state.profile.catalog.get(impl.kernel)
            try:
                cp = group_plan(state, resources, impl.kernel, cpus)
            except ValueError:
                # A call may request more workers than a restricted group.
                continue
            op = entry.instruction.op
            if (
                not entry.native
                or m % op.m
                or n % op.n
                or not entry.accepts_reduction(k)
                or (m // op.m) * (n // op.n) % cp.threads
            ):
                continue
            if entry.native.pack_symbol and op.m * k * cp.threads > resources.scratch_bytes:
                continue
            legal.append(variant)
            # A legal sampled one-row schedule can fit even when the prescribed
            # row group of the fixed control exceeds the scratch reservation.
            if entry.is_panel:
                rows = entry.options.row_group
                if m % (op.m * rows) or (
                    entry.native.pack_symbol
                    and rows * op.m * k * cp.threads > resources.scratch_bytes
                ):
                    continue
            fixed.add(impl.kernel)
        original = next(v for v in choices if v.control == "default")
        if original.implementations[0].kernel not in fixed:
            original = Alternative("default", (Implementation(),))
        controls = [
            original,
            *[v for v in choices if v.control != "default" and not v.implementations[0].kernel],
        ]
        result.append((region, tuple(controls + legal)))
    return result


def _same_decisions(trace, prefix, output_elements=None):
    """Match the generated instructions, including LLVM's parallel mutator.

    MutateParallel replaces a root annotation with a product of spatial
    extents. A later tile mutation can change the current loop prefixes. For
    exact dense tiles that product still divides the output cardinality.
    Restrict it to the original cap and recheck the actual launch separately.
    """
    from .history import _trace_value

    normalized = _trace_value(prefix)
    for candidate in (trace, trace.simplified(True)):
        rules = _trace_value(candidate.as_json()[0])
        if rules == normalized:
            return True
        if output_elements is None or len(rules) != len(normalized):
            continue
        changes = [i for i, (a, b) in enumerate(zip(rules, normalized)) if a != b]
        if len(changes) != 1:
            continue
        index = changes[0]
        op, args, attrs, outputs = rules[index]
        if op != "Annotate" or attrs != ["meta_schedule.parallel"]:
            continue
        body = prefix[index][1]
        if not isinstance(body, list) or len(body) != 2:
            continue
        limit = body[1]
        if (
            type(limit) is int
            and 0 < limit <= args[1]
            and output_elements % limit == 0
            and normalized[index] == [op, [args[0], limit], attrs, outputs]
        ):
            return True
    return False


def _assert_program(mod, workers, entry, symbol=None):
    """Check that the lowered candidate still participates in the intended operation."""
    calls = []
    extents = []

    def visit(node):
        if isinstance(node, tir.For) and node.kind == tir.ForKind.PARALLEL:
            extents.append(int(node.extent))
        if isinstance(node, tir.Call) and node.op.same_as(tvm.ir.Op.get("tir.call_extern")):
            calls.append(node.args[0].value)
        if isinstance(node, tir.Block) and AUTO in node.annotations:
            raise ValueError("unresolved intrinsic annotation")

    tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    if len(extents) != 1 or extents[0] < workers or extents[0] % workers:
        raise ValueError("missing or uneven parallel launch")
    expected = []
    if entry:
        if entry.native.pack_symbol:
            expected.append(entry.native.pack_symbol)
        expected.append(symbol)
    if calls != expected:
        raise ValueError(f"incorrect dense calls {calls}, expected {expected}")


def checked_dense_trace(ex, task, trace):
    """Reconstruct the physical schedule from legal decisions and the live library.

    Do not execute a stored postprocessor or accept a different intrinsic,
    cache transform or import. Native search may drop redundant queries.
    """
    from .history import _trace_value
    from ..tuning.evolution import trace_issue

    if (
        not ex.tune_dense
        or task.id not in ex.search_tasks
        or task.schedule not in ("auto_llvm", "auto_tensor")
    ):
        raise ValueError("unrecognized dense search task")
    original = ex.tasks[task.id].dispatched[0]
    if _tir_digest(original) != task.tir:
        raise ValueError("stale deployed TIR")
    inst, decisions = trace
    cut = [i for i, v in enumerate(inst) if v[0] == "EnterPostproc"]
    if len(cut) != 1:
        raise ValueError("expected one complete postprocessing pass")
    prefix = inst[: cut[0]]
    samples = [i for i, item in enumerate(prefix) if item[0].startswith("Sample")]
    if (
        not samples
        or sorted(d[0] for d in decisions if d[1] is not None) != samples
        or len(decisions) != len(samples)
    ):
        raise ValueError("incomplete or unexpected tiling decisions")
    # Unsimplified LLVM sketches contain read-only consumer queries. They
    # are checked in the exact prefix match below. Keep the local policy intact.
    if task.schedule == "auto_llvm" and trace_issue([i for i in inst if i[0] != "GetConsumers"]):
        raise ValueError("unverified LLVM trace")
    ctx = dense_context(ex, task.id)
    output_elements = None
    if task.schedule == "auto_llvm":
        f = original["main"]
        m, n = f.buffer_map[f.params[-1]].shape
        output_elements = int(m) * int(n)
    if not any(
        _same_decisions(sketch.trace, prefix, output_elements)
        for sketch in ctx.generate_design_space()
    ):
        raise ValueError("outside the declared dense search space")
    sch = tir.Schedule(original, seed=1)
    tir.schedule.Trace.apply_json_to_schedule([inst[: cut[0]], decisions], sch)
    sch.enter_postproc()
    if not all(p.apply(sch) for p in ctx.space_generator.postprocs):
        raise ValueError("failed dense postprocessing")
    if _trace_value(sch.trace.as_json()) != _trace_value(trace):
        raise ValueError("dense trace has unexpected decisions or postprocessing")
    entry = symbol = None
    if task.kernel:
        contract = _spec(ex, task)
        entry = contract.entry
        symbol = entry.native.symbol if entry.is_panel else contract.artifact.symbol
    _assert_program(sch.mod, task.execution.threads, entry, symbol)
    return sch.mod


def _drop_overwritten_zero(func, block_name=BLOCK):
    """Remove only the init of the verified single full-K overwrite block."""
    count = 0

    def rewrite(b):
        nonlocal count
        if b.name_hint != block_name + "_o":
            return None
        reductions = [i for i in b.iter_vars if i.iter_type == tir.IterVar.CommReduce]
        if (
            b.init is None
            or any(int(i.dom.extent) != 1 for i in reductions)
            or not isinstance(b.body, tir.Evaluate)
            or not isinstance(b.body.value, tir.Call)
        ):
            raise ValueError("expected an initializing whole-reduction call")
        count += 1
        return tir.Block(
            b.iter_vars,
            b.reads,
            b.writes,
            b.name_hint,
            b.body,
            None,
            b.alloc_buffers,
            b.match_buffers,
            b.annotations,
        )

    body = tir.stmt_functor.ir_transform(func.body, None, rewrite, ["tir.Block"])
    if count != 1:
        raise ValueError("expected exactly one overwritten initializer")
    return func.with_body(body)


def deploy(ex, task, original, ids, scheduled):
    """The searched TIR itself is deployed with the verified CPU mask."""
    from .parallel import group_plan

    state = ex.assessment.resolution
    resources = ex.study.snapshot.resources
    key = task.kernel.id if task.kernel else None
    if task.schedule == "auto_llvm":
        expected = ordinary_plan(state, resources, ids)
    else:
        expected = group_plan(state, resources, key, ids)
    if (
        task.execution != expected
        or task.id != f"{key or 'scalar'}.{task.schedule}.{task.digest[:16]}"
        or _tir_digest(original) != task.tir
    ):
        raise ValueError("stale dense task or placement")
    fn = scheduled["main"]
    if task.schedule == "identity":
        if not tvm.ir.structural_equal(original, scheduled):
            raise ValueError("identity requires the unscheduled dense")
    elif key and state.profile.catalog.get(key).is_panel:
        fn = _drop_overwritten_zero(fn)
    return tvm.IRModule({"main": fn.with_cpu_affinity(expected.cpu_ids)})


def build_dense_candidate(extraction, task_id, schedule, *, mod_name="default"):
    """Build only a reproduced candidate. No timings are manufactured here."""
    from .build import _build

    task = next((t for t in extraction.study.tasks if t.id == task_id), None)
    if task is None or not isinstance(schedule, tir.Schedule):
        raise ValueError("expected a dense search task and native schedule")
    checked = checked_dense_trace(extraction, task, schedule.trace.as_json())
    if not tvm.ir.structural_equal(checked, schedule.mod):
        raise ValueError("schedule and dense trace disagree")
    return _build(extraction, None, {}, mod_name, candidate=(task, None, checked))
