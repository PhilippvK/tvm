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

"""Physical owners of the opt-in LLVM evolutionary branch."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Optional, Tuple

from ..._schema import _Node

from ..model import _digest


@dataclass(frozen=True)
class Stream(_Node):
    """One native search per ordinary contraction, with private observations."""

    task: str
    context: str
    seed: int


def ordinary(ex, task):
    """Only direct NT INT8 reductions have a verified host search contract."""
    if task.schedule != "serial" or task.kernel or task.packing or task.layout:
        return False
    if ex.assessment.report.workloads[task.bindings[0].workload].op != "dense":
        return False
    func = ex.tasks[task.id].dispatched[0]["main"]
    args = [func.buffer_map[p] for p in func.params]
    return (
        [str(b.dtype) for b in args] == ["int8", "int8", "int32"]
        and all(len(b.shape) == 2 for b in args)
        and task.execution.threads == 1
    )


def policy(ex, queue):
    """Keep distinct physical contracts separate even when TIR shapes match."""
    manifest = ex.generation
    if not manifest.config.evolutionary:
        return None
    if (
        ex.target.kind.name != "llvm"
        or ex.runtime.name != "cpp"
        or ex.executor.name != "graph"
        or ex.deployment
        or int(ex.target.attrs.get("num-cores", 1)) != 1
    ):
        raise ValueError("LLVM evolutionary search requires a one-core host graph with C++ runtime")
    # Match the local runner at plan time too. A cross-target profile can
    # describe a single LLVM worker while requiring a remote CPU.
    from ...intrin.harness import _host

    _host(ex.target)
    eligible = {c.task for c in queue}
    result = []
    for task in ex.study.tasks:
        if task.id in eligible and ordinary(ex, task):
            group = manifest.for_task(task.id)
            if group.tasks != (task.id,):
                raise ValueError("an ordinary LLVM stream requires its own context")
            key = _digest("llvm.stream.v1", (manifest.seed, group.id, task.digest))
            result.append(Stream(task.id, group.id, 1 + int(key[:16], 16) % (2 ** 31 - 2)))
    if not result:
        raise ValueError("include a finite rule and a searchable ordinary INT8 dense call")
    return Search(tuple(result), compiler_signature())


BATCH = 16
WARMUP = 100


def population_limit(budget):
    # Avoid an unbounded loop if no draws survive postprocessing or de-duplication.
    return 2 * max(1, (budget + BATCH - 1) // BATCH)


@dataclass(frozen=True)
class Draw(_Node):
    """The identities of an ordered proposal, including those never measured."""

    digest: str
    trace: str
    rejection: Optional[str] = None


@dataclass(frozen=True)
class Batch(_Node):
    """Snapshot immediately before sampling one context. Empty means exhausted."""

    task: str
    trained: int
    learned: bool
    feedback: str
    draws: Tuple[Draw, ...]


@dataclass(frozen=True)
class Search(_Node):
    """Adaptive state contained in the atomic plan and attempt ledger checkpoint."""

    streams: Tuple[Stream, ...]
    compiler: str
    rounds: Tuple[Tuple[Batch, ...], ...] = ()
    batch_size: int = BATCH
    warmup: int = WARMUP

    def _check(self):
        if not self.streams or not self.compiler:
            raise ValueError("missing native search contract")
        if (self.batch_size, self.warmup) != (BATCH, WARMUP):
            raise ValueError("unsupported LLVM search policy")
        owners = tuple(s.task for s in self.streams)
        if len(set(owners)) != len(owners) or len({s.context for s in self.streams}) != len(owners):
            raise ValueError("duplicate LLVM search stream")
        closed = set()
        labels = {key: 0 for key in owners}
        for group in self.rounds:
            if tuple(batch.task for batch in group) != owners:
                raise ValueError("changed LLVM stream order")
            if len(closed) == len(owners):
                raise ValueError("round after all LLVM streams exhausted")
            for batch in group:
                if len(batch.draws) > self.batch_size or batch.trained < labels[batch.task]:
                    raise ValueError("invalid native batch or decreasing label count")
                if batch.learned != (batch.trained >= self.warmup):
                    raise ValueError("inconsistent LLVM warmup phase")
                if batch.task in closed and (batch.draws or batch.trained != labels[batch.task]):
                    raise ValueError("exhausted LLVM stream restarted")
                if not batch.draws:
                    closed.add(batch.task)
                labels[batch.task] = batch.trained


@lru_cache(maxsize=4)
def _binary_digest(path, mtime_ns, size):
    del mtime_ns, size
    h = hashlib.sha256()
    with path.open("rb") as binary:
        for chunk in iter(lambda: binary.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compiler_signature():
    """Bind the schedule contract to the loaded native binary, including local patches."""
    import tvm

    info = tvm.support.libinfo()
    lib = Path(tvm._ffi.base._LIB._name).resolve()
    st = lib.stat()
    return _digest(
        "llvm.compiler.v1",
        (
            info["GIT_COMMIT_HASH"],
            info["LLVM_VERSION"],
            _binary_digest(lib, st.st_mtime_ns, st.st_size),
        ),
    )


def streams(planner):
    search = planner.plan.search
    return search.streams if search else ()


# Supported postprocessed LLVM dense traces. Validate before native trace
# deserialization, including when a report and JSON database are read together.
_LLVM_INSTRUCTIONS = frozenset(
    {
        "GetBlock",
        "GetLoops",
        "SamplePerfectTile",
        "SampleCategorical",
        "Split",
        "Fuse",
        "Reorder",
        "Annotate",
        "Unannotate",
        "EnterPostproc",
        "GetChildBlocks",
        "CacheWrite",
        "ReverseComputeAt",
        "Vectorize",
        "Parallel",
        "DecomposeReduction",
        "Unroll",
    }
)
_LLVM_ATTRIBUTES = frozenset(
    {
        "meta_schedule.tiling_structure",
        "meta_schedule.parallel",
        "meta_schedule.vectorize",
        "meta_schedule.unroll_explicit",
        "pragma_auto_unroll_max_step",
        "pragma_unroll_explicit",
    }
)


def trace_issue(instructions):
    """The ordinary branch can neither change the ABI nor import an implementation."""
    kinds = []
    for kind, _, attrs, _ in instructions:
        kinds.append(kind)
        if kind not in _LLVM_INSTRUCTIONS:
            return f"unsupported LLVM instruction {kind}"
        if kind in ("Annotate", "Unannotate") and (
            len(attrs) != 1 or attrs[0] not in _LLVM_ATTRIBUTES
        ):
            return "unexpected LLVM annotation"
    if kinds.count("EnterPostproc") != 1 or "SamplePerfectTile" not in kinds:
        return "missing sampled LLVM schedule"
    return None
