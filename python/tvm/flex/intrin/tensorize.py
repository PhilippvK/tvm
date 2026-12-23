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

"""On-demand materialization shared by TIR schedules and Relay's TE schedules."""

from dataclasses import dataclass
from functools import lru_cache
import threading

from tvm import ir, tir
from tvm.script import tir as T

from .artifact import Artifact, artifact
from .schema import Kernel

_REGISTRY_LOCK = threading.RLock()


@dataclass(frozen=True)
class Binding:
    """One validated kernel, its import payload and process-local TIR registry name."""

    kernel: Kernel
    artifact: Artifact

    def __post_init__(self):
        if self.kernel.digest != self.artifact.kernel_digest:
            raise ValueError("artifact and kernel disagree")

    @property
    def name(self):
        return "flex_" + self.artifact.key


def update(binding, a, b, acc):
    """Emit the shared read-modify-write ABI. A value result has exactly one lane."""
    abi = binding.kernel.abi
    value = abi.passing == "value"
    params = {
        "a": a.access_ptr("r"),
        "b": b.access_ptr("r"),
        "acc": acc.vload([0]) if value else acc.access_ptr("rw"),
    }
    call = tir.call_extern(
        abi.accumulator if value else "void",
        binding.artifact.symbol,
        *(params[key] for key in abi.order),
    )
    return acc.vstore([0], call) if value else tir.Evaluate(call)


def _description(op):
    n, k = op.n, op.k
    lhs, rhs, out = op.lhs, op.rhs, op.accumulator

    # A scalar reduction has no spatial iterator. A unit spatial axis
    # would be dropped when TVM blockizes the consuming loop.
    if n == 1:

        @T.prim_func
        def dot(
            a: T.Buffer((k,), lhs, offset_factor=1),
            b: T.Buffer((1, k), rhs, offset_factor=1),
            c: T.Buffer((1,), out, offset_factor=1),
        ):
            with T.block("root"):
                T.reads(c[0], a[0:k], b[0, 0:k])
                T.writes(c[0])
                for r in range(k):
                    with T.block("update"):
                        vr = T.axis.reduce(k, r)
                        c[0] = c[0] + T.cast(a[vr], out) * T.cast(b[0, vr], out)

        return dot

    @T.prim_func
    def desc(
        a: T.Buffer((k,), lhs, offset_factor=1),
        b: T.Buffer((n, k), rhs, offset_factor=1),
        c: T.Buffer((n,), out, offset_factor=1),
    ):
        with T.block("root"):
            T.reads(c[0:n], a[0:k], b[0:n, 0:k])
            T.writes(c[0:n])
            for j, r in T.grid(n, k):
                with T.block("update"):
                    vj, vr = T.axis.remap("SR", [j, r])
                    c[vj] = c[vj] + T.cast(a[vr], out) * T.cast(b[vj, vr], out)

    return desc


@lru_cache(maxsize=64)
def _pair(binding):
    desc = _description(binding.kernel.instruction.op)
    root = desc.body.block
    a, b, c = [desc.buffer_map[v] for v in desc.params]
    body = tir.AttrStmt(
        tir.const(0, "int32"),
        "pragma_" + binding.artifact.pragma,
        tir.StringImm(binding.artifact.payload),
        update(binding, a, b, c),
    )
    impl = tir.Block([], root.reads, root.writes, "root", body)
    return desc, desc.with_body(tir.BlockRealize([], True, impl))


def register(resolution, entry_id, *, compiler=None):
    """Register only a selected implementation. Never overwrite another definition."""
    imported = artifact(resolution, entry_id, compiler=compiler)
    binding = Binding(resolution.profile.catalog.get(entry_id), imported)
    with _REGISTRY_LOCK:
        desc, impl = _pair(binding)
        existing = tir.TensorIntrin.get(binding.name, allow_missing=True)
        if existing is None:
            tir.TensorIntrin.register(binding.name, desc, impl)
        elif not (
            ir.structural_equal(existing.desc, desc) and ir.structural_equal(existing.impl, impl)
        ):
            raise ValueError(f"conflicting TensorIntrin definition for {binding.name}")
    return binding


def tensorized_tile(binding):
    """A complete update tile for independent correctness checks or later measurement."""
    desc = _description(binding.kernel.instruction.op)
    schedule = tir.Schedule(ir.IRModule({"main": desc.with_attr("global_symbol", "flex_tile")}))
    loop = schedule.get_loops(schedule.get_block("update"))[0]
    schedule.tensorize(loop, binding.name)
    return schedule.mod
