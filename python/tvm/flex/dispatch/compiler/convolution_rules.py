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

"""Independent matching branches and a single strict postprocessor."""
import tvm
from tvm import meta_schedule as ms, tir
from tvm.meta_schedule.postproc import PyPostproc
from tvm.meta_schedule.utils import derived_object

from .auto_dense import AUTO, STRUCTURES, _size
from .convolution_tile import PRODUCT, PATCH, STORE, SCATTER, transpose, rescale

OWNER = "flex.convolution_task"
UNROLL = "flex.unroll_columns"
TILING = "meta_schedule.tiling_structure"


def _child(s, structure, unroll):
    def generate(sch):
        block = sch.get_block(PRODUCT)
        if structure:
            rule = ms.schedule_rule.MultiLevelTilingWithIntrin(
                s.name, structure, max_innermost_factor=64
            )
            (sch,) = rule.apply(sch, block)
            if not any(
                sch.get(b).name_hint == PRODUCT + "_o"
                for b in sch.get_child_blocks(sch.get_block("root"))
            ):
                return sch
            outer = sch.get_block(PRODUCT + "_o")
        else:
            if s.geometry:
                oc, lane, _ = sch.get_loops(block)
            else:
                lane, j, r = sch.get_loops(block)
                oc, col = sch.split(j, [None, s.entry.instruction.op.n])
                sch.reorder(oc, lane, col, r)
            outer = sch.blockize(lane, preserve_unit_iters=False)
            sch.annotate(outer, AUTO, s.name)
            factors = sch.sample_perfect_tile(oc, n=2, max_innermost_factor=16)
            sch.split(oc, factors)
        sch.annotate(outer, OWNER, s.task.id)
        sch.annotate(outer, UNROLL, int(unroll))
        return sch

    return ms.space_generator.ScheduleFn(generate, sch_rules=[], postprocs=[], mutator_probs={})


def _order(sch, block, s):
    loops = sch.get_loops(block)
    if not s.update:
        return list(loops), []
    inner = sch.get(sch.get_block(PRODUCT))
    structure = str(inner.annotations.get(TILING, ""))
    if structure not in STRUCTURES:
        raise ValueError("unrecognized update rule")
    spatial, reduction = [], []
    it = iter(loops)
    for kind in structure:
        if kind == "R":
            reduction.append(next(it))
        else:
            oc, lane = next(it), next(it)
            if _size(sch, lane) != 1:
                raise ValueError("a broadcast group cannot be split")
            spatial.extend([oc, lane])
    if list(it) or any(_size(sch, r) != 1 for r in reduction):
        raise ValueError("a whole broadcast reduction cannot be divided")
    # Keep one accumulator live, even when MLT has interleaved unit K loops.
    sch.reorder(*spatial, *reduction)
    return spatial, reduction


def _postprocess(sch, regions):
    block = sch.get_block(PRODUCT + "_o")
    attrs = sch.get(block).annotations
    owner = str(attrs.get(OWNER, ""))
    s = regions.get(owner)
    if s is None or str(attrs.get(AUTO, "")) != s.name or UNROLL not in attrs:
        raise ValueError("unmatched or ambiguous convolution branch")
    unroll = int(attrs[UNROLL])
    if unroll not in (0, 1):
        raise ValueError("unexpected unroll annotation")
    for attribute in (AUTO, UNROLL):
        sch.unannotate(block, attribute)
    if s.update and not s.geometry:
        inner = sch.get(sch.get_block(PRODUCT))
        structure = str(inner.annotations.get(TILING, ""))
        if structure not in STRUCTURES:
            raise ValueError("unrecognized update rule")
        loops = sch.get_loops(block)
        first = 2 * structure.index("R")
        if unroll:
            sch.unroll(loops[-1])
        sch.decompose_reduction(block, loops[first])
        sch.tensorize(block, s.name)
        if symbols(sch.mod) != s.symbols:
            raise ValueError("unexpected partial reduction call")
        return s
    spatial, reductions = _order(sch, block, s)
    if s.finish and s.finish.scatter:
        whole = sch.fuse(*spatial)
        group, column = sch.split(whole, [None, s.finish.columns])
    else:
        column = spatial[-2 if reductions else -1]
    if unroll:
        sch.unroll(column)
    if s.geometry:
        store = sch.get_block(STORE)
        sch.reverse_compute_at(store, column, preserve_unit_loops=True)
        if s.finish and s.finish.scatter:
            transpose_out = sch.get_block(SCATTER)
            sch.reverse_compute_at(transpose_out, group, preserve_unit_loops=True)
            out = sch.get_loops(transpose_out)[-2]
            sch.tensorize(out, transpose(s, scatter=True), preserve_unit_iters=False)
        if s.finish:
            sch.tensorize(sch.get_loops(store)[-1], rescale(s), preserve_unit_iters=False)
    if reductions:
        sch.decompose_reduction(block, reductions[0])
    sch.tensorize(block, s.name, preserve_unit_iters=bool(reductions))
    if s.pack:
        r, lane = sch.get_loops(sch.get_block(PATCH))
        chunk, i = sch.split(r, [None, s.pack.columns])
        part, j = sch.split(lane, [None, s.pack.rows])
        sch.reorder(chunk, part, i, j)
        sch.tensorize(i, transpose(s, scatter=False), preserve_unit_iters=False)
    if s.entry.native and s.entry.native.pack_symbol:
        row = sch.get_loops(sch.get_block(PATCH))[0]
        sch.tensorize(row, s.name + "_pack", preserve_unit_iters=False)
    if symbols(sch.mod) != s.symbols:
        raise ValueError("unexpected set or order of tensorized calls")
    return s


def symbols(mod):
    calls = []

    def visit(node):
        if isinstance(node, tir.Call) and node.op.name == "tir.call_extern":
            calls.append(node.args[0].value)

    tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    return tuple(calls)


@derived_object
class _Guard(PyPostproc):
    def __init__(self, regions):
        self.regions = regions

    def _initialize_with_tune_context(self, context):
        pass

    def apply(self, sch):
        try:
            _postprocess(sch, self.regions)
            return True
        except (ValueError, tvm.error.TVMError):
            return False

    def clone(self):
        return _Guard(self.regions)

    def __str__(self):
        return "ConvolutionTensorize"


def generator(regions):
    children = [
        _child(s, structure, unroll)
        for s in regions
        for structure in (STRUCTURES if s.update else (None,))
        for unroll in (False, True)
    ]
    return ms.space_generator.SpaceGeneratorUnion(
        children,
        sch_rules=[],
        postprocs=[_Guard({s.task.id: s for s in regions})],
        mutator_probs={ms.mutator.MutateTileSize(): 1.0},
    )
