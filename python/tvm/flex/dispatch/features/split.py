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

"""Deterministic partitions that never divide a connected set of related examples."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Tuple

from ..model import _Document, _Node, VERSION, _required, _unique, _digest


@dataclass(frozen=True)
class Example(_Node):
    """Labels for grouping only. The caller defines the source, family and repeat group."""

    id: str
    source: str
    family: str
    repeat: str
    target: str

    def _check(self):
        _required(self, "id", "source", "family", "repeat", "target")


@dataclass(frozen=True)
class Split(_Document):
    dataset: str
    seed: int
    fraction: float
    train: Tuple[str, ...]
    validation: Tuple[str, ...]
    target_test: Tuple[str, ...]
    excluded: Tuple[str, ...]
    held_targets: Tuple[str, ...]
    issues: Tuple[str, ...]
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "dataset")
        if not 0 < self.fraction < 1:
            raise ValueError("validation fraction must be strictly between zero and one")
        _unique(self.train + self.validation + self.target_test + self.excluded, "partition member")
        _unique(self.held_targets, "reserved target")


def _components(items):
    owners = {}
    parents = {item.id: item.id for item in items}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for item in items:
        for field in ("source", "family", "repeat"):
            key = (field, getattr(item, field))
            first = owners.setdefault(key, item.id)
            parents[root(item.id)] = root(first)
    groups = defaultdict(list)
    for item in items:
        groups[root(item.id)].append(item)
    return list(groups.values())


def _reserve(groups, targets):
    live, test, excluded = [], [], []
    for group in groups:
        if any(item.target in targets for item in group):
            for item in group:
                (test if item.target in targets else excluded).append(item.id)
        else:
            live.append(group)
    return live, tuple(sorted(test)), tuple(sorted(excluded))


def _ids(groups):
    return tuple(sorted(item.id for group in groups for item in group))


def split(examples, *, seed=1, fraction=0.2, held_targets=None):
    """Partition independent groups. None reserves a target when two other groups survive.

    Explicit target holdouts take priority. Linked examples on other targets are
    excluded from the split rather than leaking to training or target evaluation.
    """
    if type(fraction) not in (int, float) or not 0 < fraction < 1:
        raise ValueError("validation fraction must be strictly between zero and one")
    items = tuple(sorted(examples, key=lambda x: x.id))
    _unique((s.id for s in items), "example")
    targets = {s.target for s in items}
    groups = _components(items)
    issues = []
    if held_targets is None:
        options = []
        for target in sorted(targets):
            live, _, excluded = _reserve(groups, {target})
            if len(live) >= 2:
                options.append((len(excluded), _digest("split.target", (seed, target)), target))
        held_targets = (min(options)[2],) if options else ()
        if not options:
            issues.append("no-independent-target")
    held_targets = tuple(sorted(held_targets))
    if not set(held_targets) <= targets:
        raise ValueError("unknown reserved target")
    live, test, excluded = _reserve(groups, set(held_targets))
    if len(live) < 2:
        issues.append("no-independent-validation")
        if not live:
            issues.append("no-training-groups")
        cutoff = 0
    else:
        live.sort(key=lambda g: _digest("split.fold", (seed, _ids([g]))))
        cutoff = max(1, min(len(live) - 1, round(fraction * len(live))))
    return Split(
        _digest("split.dataset", items),
        seed,
        fraction,
        _ids(live[cutoff:]),
        _ids(live[:cutoff]),
        test,
        excluded,
        held_targets,
        tuple(issues),
    )
