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

"""Plan worker placement without launching workers or assuming a board's CPU numbering."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Mapping as TypedMapping, Optional, Tuple

from .._schema import _Node
from .binding import Resolution
from .model import Runtime


@dataclass(frozen=True)
class GroupResolution(Resolution):
    """A fixed deployment snapshot. Never constructed by plain Target resolution."""

    features: TypedMapping[str, Tuple[int, ...]]
    vector_bytes: int
    object_digests: TypedMapping[str, str]
    excluded: TypedMapping[str, str]


@dataclass(frozen=True)
class ExecutionPlan(_Node):
    """Conditional resource assignment. A plan alone never enables a kernel."""

    resolution_digest: str
    runtime: Runtime
    family: Optional[str]
    group: str
    threads: int
    cpu_ids: Optional[Tuple[int, ...]]

    def _check(self):
        if self.threads < 1 or (self.threads > 1 and self.runtime.threading == "none"):
            raise ValueError("invalid number of threads for selected runtime")
        if self.group != "all" and self.cpu_ids is None:
            raise ValueError("restricted group requires pinning")
        if self.cpu_ids is not None:
            if not self.runtime.affinity:
                raise ValueError("runtime does not support affinity")
            if (
                len(self.cpu_ids) != self.threads
                or len(set(self.cpu_ids)) != self.threads
                or min(self.cpu_ids) < 0
            ):
                raise ValueError("expected a distinct nonnegative CPU for each worker")

    def bind_worker(self, worker, pin=None):
        """Call pin(worker_index, cpu_id) inside a worker. Propagate failures to its caller."""
        if type(worker) is not int or not 0 <= worker < self.threads:
            raise ValueError("worker index is outside the plan")
        if self.cpu_ids is None:
            return
        if not callable(pin):
            raise ValueError("a runtime pinning callback is required")
        if pin(worker, self.cpu_ids[worker]) is False:
            raise RuntimeError(f"affinity failed for worker {worker}")


def _topology(core, supplied):
    """Revalidate supplied IDs jointly with the groups declared in the profile."""
    if supplied is None:
        return core
    if not isinstance(supplied, Mapping):
        raise ValueError("topology must map group names to CPU IDs")
    if set(supplied).difference({"all", *(g.name for g in core.groups)}):
        raise ValueError("unknown topology group")

    def ids(name, declared):
        if name not in supplied:
            return declared
        values = supplied[name]
        if not isinstance(values, (tuple, list)):
            raise ValueError(f"topology for {name} must enumerate CPU IDs")
        if declared is not None and declared != tuple(values):
            raise ValueError(f"topology conflicts with profile for {name}")
        return tuple(values)

    groups = tuple(replace(g, cpu_ids=ids(g.name, g.cpu_ids)) for g in core.groups)
    return replace(core, cpu_ids=ids("all", core.cpu_ids), groups=groups)


def plan_execution(
    resolution: Resolution,
    *,
    family=None,
    threads=None,
    topology=None,
    pinning_supported=False,
    cpu_ids=None,
    parallel=False,
):
    """Plan a scalar or requested family under the target's global thread budget.

    The default uses at most the eligible group's capacity. An explicit count
    must fit both limits. Heterogeneous family plans require verified physical
    IDs and a runtime adapter capable of pinning, even with one worker. Callers
    must separately check kernel availability before executing a family.
    A verified deployment can restrict a call to an ordered subset of
    its eligible group. Selection does not renumber the physical CPUs.
    """
    core = _topology(resolution.profile.core, topology)
    group = "all"
    if family is not None:
        if family not in resolution.requested:
            raise ValueError(f"family {family!r} was not requested")
        model = next(f for f in resolution.profile.families if f.name == family)
        group = model.group

    selected = core if group == "all" else next(g for g in core.groups if g.name == group)
    limit = min(resolution.threads, selected.count or resolution.threads)
    if type(parallel) is not bool or (
        parallel
        and (family is not None or not isinstance(resolution, GroupResolution) or cpu_ids is None)
    ):
        raise ValueError("parallel scalar TIR requires a verified explicit deployment")
    if cpu_ids is not None:
        if not isinstance(resolution, GroupResolution) or topology is None or not selected.cpu_ids:
            raise ValueError("explicit CPU selection requires verified deployment and topology")
        if (
            not isinstance(cpu_ids, (list, tuple))
            or not cpu_ids
            or any(type(i) is not int for i in cpu_ids)
        ):
            raise ValueError("an ordered nonempty sequence of CPU IDs is required")
        cpu_ids = tuple(cpu_ids)
        chosen = set(cpu_ids)
        if tuple(i for i in selected.cpu_ids if i in chosen) != cpu_ids:
            raise ValueError(f"CPU IDs must form an ordered subset of {group}")
        if family is not None and any(
            not chosen.issubset(resolution.features.get(ext, ())) for ext in model.requires
        ):
            raise ValueError(f"unverified capability for selected CPUs in {group}")
        if family is None and not parallel and len(cpu_ids) != 1:
            raise ValueError("a scalar call requires exactly one CPU")
        if threads is not None and threads != len(cpu_ids):
            raise ValueError("CPU count disagrees with requested threads")
        threads = len(cpu_ids) if threads is None else threads
    if threads is None:
        threads = limit
    if type(threads) is not int or not 1 <= threads <= limit:
        raise ValueError(f"threads={threads} exceeds the valid range 1..{limit} for {group}")

    ids = None
    if topology is not None or (family is not None and core.groups):
        if not resolution.runtime.affinity:
            raise ValueError("runtime does not support affinity")
        if core.cpu_ids is None or selected.cpu_ids is None:
            raise ValueError(f"verified physical topology required for all CPUs and {group}")
        if pinning_supported is not True:
            raise ValueError("runtime adapter must support pinning")
        ids = cpu_ids if cpu_ids is not None else selected.cpu_ids[:threads]
    return ExecutionPlan(resolution.digest, resolution.runtime, family, group, threads, ids)
