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

"""Bind the approved three-call fixture to four separate measured deployments."""

from dataclasses import dataclass, replace
import hashlib
import time
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Tuple

import numpy as np

from tvm.driver.tvmc.frontends import load_model
from tvm.flex._schema import canonical_json
from tvm.flex.intrin.packing import pack_weight
from .. import compiler, space, tuning
from ..model import _Document, _digest, VERSION
from ..validation import Case
from ..validation.protocol import Import, Signature
from ..validation.study import _imports, _validate, _host_config
from . import protocol as p


# SHA256 of the ordered (variant, rule, order, factor, unroll, TIR digest)
# rows from the reviewed Stage 8E.1 preflight. Exclude compiler-bound IDs.
EXPECTED = {
    "c": "14e03b5c99e9810494d62ff0451d4b877c5c0e27047ef103b7c30aae4f114d09",
    "llvm": "53c4d99ee88cee26738a34b0e497faa24859e8bea859ea9ab3fdcd40e63d11f0",
}
QUEUE = _digest("measurement.queues", EXPECTED)
NAMES = ("x", "w")


def check_rows(backend, rows):
    if hashlib.sha256(canonical_json(tuple(rows)).encode()).hexdigest() != EXPECTED[backend]:
        raise ValueError(f"{backend} queue differs from approved preflight")


@dataclass(frozen=True)
class Bound(_Document):
    """Program and input identities that must match before native selection."""

    condition: str
    extraction: str
    source: str
    model: Signature
    tasks: Mapping[str, Signature]
    controls: Mapping[str, Signature]
    kernels: Tuple[Import, ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        if not self.condition.startswith("measured-v1."):
            raise ValueError("expected a measured deployment")
        p._hash(self.condition.split(".")[1])
        if len(self.tasks) != 10 or len(self.controls) != 6:
            raise ValueError("incomplete case coverage")

    @property
    def key(self):
        return "measured-v1." + _digest("measurement.binding", self)


@dataclass(frozen=True, eq=False)
class Study:
    """Process-local artifacts of one partition. No durations are supplied by the caller."""

    base: compiler.Extraction
    planner: tuning.Planner
    contract: Bound
    rows: tuple
    model: Case
    cases: Mapping[str, Case]
    controls: Mapping[str, Case]


@dataclass(frozen=True)
class _Limits:
    max_argument_bytes: int = 1024


def _cases(base, packing=None):
    x = np.arange(-13, 11, dtype="int8").reshape(3, 8)
    w = np.arange(32, dtype="int8").reshape(4, 8)
    weights = (w, w + 1, w - 18)
    expected = tuple(x.astype("int32") @ v.astype("int32").T for v in weights)
    model = Case((x, weights[2]), (*expected, expected[0]))
    tasks = {t.id: t for t in base.study.tasks}
    catalog = base.assessment.resolution.profile.catalog
    cases, controls = {}, {}
    for link in base.links:
        (name,) = link.calls
        index = int(name.removeprefix("call"))
        task = tasks[link.task]
        weight = weights[index]
        if task.packing:
            spec = catalog.get(task.kernel.id)
            start = time.perf_counter_ns() if packing is not None else None
            weight = pack_weight(weight, spec)
            if packing is not None:
                packing[link.variant] = time.perf_counter_ns() - start
        case = Case((x, weight), (expected[index],))
        if link.task in base.search_tasks:
            cases[link.task] = case
        else:
            controls[link.variant] = case
    _validate(base, dict(zip(NAMES, model.inputs)), model.outputs, cases, _Limits())
    return model, cases, controls


def prepare(root, contract, backend, partition, *, packing=None):
    """Reject altered inputs, layouts or emitted TIR before a paid submission."""
    if not isinstance(contract, p.Contract) or contract.queue != QUEUE:
        raise ValueError("unexpected pilot queue commitment")
    condition = contract.condition(backend, partition)
    root = Path(root).resolve()
    target = (
        f"{backend} -device=flex_cpu -profile={root/'profile.json'} "
        "-intrinsics=portable_multi_dotp,portable_dotp"
    )
    model = load_model(str(root / "graph.relay"), generate_missing_params=False)
    base = compiler.extract(
        model.mod,
        target,
        model.params,
        numerical="signed-exact-v1",
        protocol=condition,
        toolchain=_digest("measurement.toolchain", contract.toolchain),
    )
    _host_config(base)
    reference, cases, controls = _cases(base, packing)
    bound = Bound(
        condition,
        _digest("measurement.study", base.study),
        base.source.digest,
        reference.signature,
        {k: c.signature for k, c in cases.items()},
        {k: c.signature for k, c in controls.items()},
        tuple(_imports(base)),
    )
    snapshot = replace(base.study.snapshot, protocol=bound.key)
    base = replace(base, study=replace(base.study, snapshot=snapshot))
    config = space.Config(
        orders=("mn",), row_tiles=(3,), unroll=(), mutate_rows=False, union=partition == "union"
    )
    planner = tuning.create(base, budget=20, seed=p.SEED, config=config, baseline="both")
    mapped = {
        b.task: cases[a.task]
        for a, b in zip(base.links, planner.extraction.links, strict=True)
        if a.task in cases
    }
    names = {l.task: l.variant for l in planner.extraction.links}
    rows = tuple(
        (names[c.task], c.rule, c.order, c.factor, c.unroll, c.digest) for c in planner.plan.initial
    )
    if (
        len(planner.plan.candidates) != 20
        or len(planner.spaces.contexts) != (8 if config.union else 10)
        or set(mapped) != set(planner.extraction.search_tasks)
    ):
        raise ValueError("incomplete pilot partition")
    check_rows(backend, rows)
    return Study(
        base, planner, bound, rows, reference, MappingProxyType(mapped), MappingProxyType(controls)
    )


def tile_case(state, name):
    """One signed update and its nonzero initial accumulator."""
    op = state.profile.catalog.get(name).instruction.op
    values = np.array([-128, 127, -1, 0, 1, -127, 3, 64], dtype=op.lhs)
    a = np.resize(values, (op.k,))
    b = np.resize(np.roll(values, -1), (op.n, op.k))
    initial = np.arange(op.n, dtype=op.accumulator) - 17
    expected = initial + b.astype("int32") @ a.astype("int32")
    return Case((a, b), (expected,)), initial
