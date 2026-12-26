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

"""Versioned configuration and ownership of serial MetaSchedule contexts."""

from dataclasses import dataclass
from typing import Mapping, Tuple

from ..._schema import _Node
from ..compiler.extraction import Link
from ..model import VERSION, Snapshot, _Document, _digest, _unique


@dataclass(frozen=True)
class Config(_Document):
    """Finite schedules and optional LLVM search. Tile and unroll factors are exact."""

    rules: Tuple[str, ...] = ("serial", "tiled")
    orders: Tuple[str, ...] = ("mn", "nm")
    row_tiles: Tuple[int, ...] = (1, 2, 3, 4, 8)
    unroll: Tuple[int, ...] = (2, 3, 4)
    max_schedules: int = 12
    mutate_rows: bool = True
    union: bool = True
    version: int = VERSION

    def _check(self):
        super()._check()
        for key in ("rules", "orders", "row_tiles", "unroll"):
            values = getattr(self, key)
            _unique(values, key)
            if not values and key != "unroll":
                raise ValueError(f"{key} must have at least one choice")
        if set(self.rules) - {"serial", "tiled", "llvm", "fused_local"} or set(self.orders) - {
            "mn",
            "nm",
        }:
            raise ValueError("unknown serial rule or order")
        if not self.finite_rules:
            raise ValueError("LLVM search needs at least one finite rule")
        if any(n < 1 or n >= 2 ** 31 for n in self.row_tiles) or any(
            n < 2 or n >= 2 ** 31 for n in self.unroll
        ):
            raise ValueError("invalid row tile or unroll factor")
        if self.max_schedules < 1:
            raise ValueError("max_schedules must be positive")

    @property
    def evolutionary(self):
        return "llvm" in self.rules

    @property
    def finite_rules(self):
        # The adaptive branch is generated only after a live session starts.
        return tuple(rule for rule in self.rules if rule != "llvm")

    @property
    def digest(self):
        return _digest("space.config", self)


@dataclass(frozen=True)
class Group(_Node):
    """The first task supplies the native input for this compatibility class."""

    id: str
    tasks: Tuple[str, ...]
    links: Tuple[Link, ...]

    def _check(self):
        _unique(self.tasks, "context member")
        if not self.tasks or set(self.tasks) != {link.task for link in self.links}:
            raise ValueError("context ownership disagrees with source links")


@dataclass(frozen=True)
class Manifest(_Document):
    """Serializable context descriptions. Executable callbacks stay process-local."""

    snapshot: Snapshot
    config: Config
    seed: int
    contexts: Tuple[Group, ...]
    excluded: Mapping[str, str]
    version: int = VERSION

    def _check(self):
        super()._check()
        if not 0 < self.seed < 2 ** 31:
            raise ValueError("seed must be a positive signed 32-bit integer")
        _unique((group.id for group in self.contexts), "context ID")
        owners = [name for group in self.contexts for name in group.tasks]
        _unique(owners + list(self.excluded), "task ownership")
        if set(self.excluded.values()) - {"control", "simple", "unsupported"}:
            raise ValueError("unknown context exclusion")

    def for_task(self, task):
        for group in self.contexts:
            if task in group.tasks:
                return group
        raise ValueError(f"no context for {task}")


def check_options(config, seed):
    if type(seed) is not int or not 0 < seed < 2 ** 31:
        raise ValueError("seed must be a positive signed 32-bit integer")
    if not isinstance(config, Config):
        raise ValueError("expected a serial Config")
