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

"""Bind grouped fixed lowering to verified CPU capabilities and native objects."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Tuple

from ...intrin.match import inventory
from ...target import plan_execution
from ...target.execution import GroupResolution
from ...target.legality import _assess


@dataclass(frozen=True)
class CPUDeployment:
    """Physical evidence independent of the requested Resources topology.

    features maps a verified ISA extension to the CPU IDs supporting it.
    objects carries the relocatable payloads needed at final link time.
    No ABI or capability is inferred from a CPU number or thread count.
    """

    features: Mapping[str, Tuple[int, ...]]
    vector_bytes: int
    objects: Mapping[str, bytes] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        features = {}
        for feature, ids in self.features.items():
            ids = tuple(ids)
            if (
                not ids
                or len(ids) != len(set(ids))
                or any(type(i) is not int or i < 0 for i in ids)
            ):
                raise ValueError(f"invalid CPU capability list for {feature}")
            features[feature] = tuple(sorted(ids))
        if type(self.vector_bytes) is not int or self.vector_bytes < 1:
            raise ValueError("invalid vector length")
        if any(not isinstance(obj, bytes) for obj in self.objects.values()):
            raise ValueError("expected immutable native object bytes")
        object.__setattr__(self, "features", MappingProxyType(features))
        object.__setattr__(self, "objects", MappingProxyType(dict(self.objects)))

    def assess(self, original, resources):
        """Recompute every legality decision before extraction and before materialization."""
        state = original.resolution
        if (
            state.kind != "llvm"
            or state.runtime.mode != "cpp"
            or state.runtime.threading != "thread_pool"
            or not state.runtime.affinity
            or not state.requested
            or set(state.requested) - {"rvv", "ime1"}
        ):
            raise ValueError("grouped lowering requires an RVV or IME1 target and a native pool")
        if resources.workers < state.threads:
            raise ValueError("insufficient workers for the requested thread budget")
        if not resources.pinning:
            raise ValueError("a runtime pinning adapter is required")
        if not resources.topology.get("all"):
            raise ValueError("verified physical topology required")
        cpu_ids = resources.topology["all"]
        if not set(cpu_ids).issubset(self.features.get("rvv", ())):
            raise ValueError("RVV capability is unverified for the selected CPUs")
        if self.vector_bytes < 16:
            raise ValueError("insufficient RVV vector length")
        for family in state.requested:
            plan = plan_execution(
                state, family=family, topology=resources.topology, pinning_supported=True
            )
            if not set(plan.cpu_ids).issubset(self.features.get(family, ())):
                raise ValueError(f"{family} capability missing for the planned CPU group")
        objects = {}
        if "ime1" in state.requested:
            from ...intrin.ime1 import object_digest

            if self.vector_bytes != 32:
                raise ValueError("IME1 requires exactly 32 bytes per vector register")
            objects["ime1"] = object_digest(self.objects.get("ime1"))
        if set(self.objects) != set(objects):
            raise ValueError("unexpected native object")
        bound = inventory(
            GroupResolution(
                **vars(state),
                features=self.features,
                vector_bytes=self.vector_bytes,
                object_digests=objects,
            )
        )
        if bound.unavailable:
            raise ValueError(f"unsupported grouped target: {dict(bound.unavailable)}")
        return _assess(bound, original.report).require_scalar()


def group_plan(state, resources, kernel):
    """Use one worker for scalar control or the family's available hardware budget."""
    family = state.profile.catalog.get(kernel).family if kernel else None
    return plan_execution(
        state,
        family=family,
        threads=None if family else 1,
        topology=resources.topology,
        pinning_supported=resources.pinning,
    )
