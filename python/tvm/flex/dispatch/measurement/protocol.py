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

"""Versioned evidence and deterministic budgets for the first serial CPU pilot."""

from dataclasses import dataclass
import random
import re
from typing import Mapping, Tuple

from ..model import _Document, _Node, _digest, VERSION

BACKENDS = ("c", "llvm")
PARTITIONS = ("separate", "union")
CONTROLS = ("default", "trivial")
BOUNDARIES = ("tile", "scheduled", "graph")
TILES = ("i8_dot4", "i8_multi4", "unrolled")
SEED = 71
CPU, SIBLING = 1, 19
WALL_SECONDS = 10800
BUILD_SECONDS, OBSERVATION_SECONDS = 60, 30
# The native bridge supports larger batches for explicitly versioned experiments.
# Keep the pilot's contract, reader and debit limit fixed at the original 256.
NATIVE_COUNTS = tuple(1 << i for i in range(13))
COUNTS = NATIVE_COUNTS[:9]
WARMUP, REPEATS = 5, 20
CLOCK_READS = 1000
RESOLUTION_TICKS = 1000


def _hash(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a SHA256 digest")


@dataclass(frozen=True)
class Item(_Node):
    """One budgeted observation, including its position within a candidate queue."""

    backend: str
    boundary: str
    label: str
    index: int = 0

    def _check(self):
        if self.backend not in BACKENDS or self.boundary not in BOUNDARIES:
            raise ValueError("unknown backend or boundary")
        if self.boundary == "tile":
            valid = self.label in TILES and self.index == 0
        elif self.boundary == "graph":
            valid = self.label in CONTROLS + PARTITIONS and self.index == 0
        elif self.label in CONTROLS:
            valid = 0 <= self.index < 3
        else:
            valid = self.label in PARTITIONS and 1 <= self.index <= 20
        if not valid:
            raise ValueError("invalid pilot observation")

    @property
    def key(self):
        return f"{self.backend}-{self.boundary}-{self.label}-{self.index:02d}"

    @property
    def group(self):
        return f"{self.backend}-{self.boundary}"

    @property
    def candidate(self):
        return self.boundary == "scheduled" and self.label in PARTITIONS


def order():
    """Randomize conditions within a slot, retaining the generation order of each plan."""
    rng = random.Random(SEED)
    queue = []

    def add(items):
        items = list(items)
        rng.shuffle(items)
        queue.extend(items)

    for name in TILES:
        add(Item(b, "tile", name) for b in BACKENDS)
    for call in range(3):
        for label in CONTROLS[:: (-1) ** call]:
            add(Item(b, "scheduled", label, call) for b in BACKENDS)
    for slot in range(1, 21):
        add(Item(b, "scheduled", mode, slot) for b in BACKENDS for mode in PARTITIONS)
    # Reverse the control order once more for the held-out graphs.
    for label in reversed(CONTROLS):
        add(Item(b, "graph", label) for b in BACKENDS)
    add(Item(b, "graph", mode) for b in BACKENDS for mode in PARTITIONS)
    return tuple(queue)


def anchor(backend, boundary):
    """Fixed calibration references. Each has one ordinary observation as well."""
    label, index = {
        "tile": ("unrolled", 0),
        "scheduled": ("separate", 19),
        "graph": ("trivial", 0),
    }[boundary]
    return Item(backend, boundary, label, index)


def call_limit():
    return len(order()) * ((WARMUP + REPEATS) * max(COUNTS) + 2) + len(BACKENDS) * len(
        BOUNDARIES
    ) * sum(COUNTS)


@dataclass(frozen=True)
class Contract(_Document):
    """Freeze the measurement domain before deriving native task and plan identities."""

    run: str
    host: Mapping[str, object]
    toolchain: Mapping[str, object]
    queue: str
    version: int = VERSION

    def _check(self):
        super()._check()
        if not self.run.strip() or not self.host or not self.toolchain:
            raise ValueError("missing measured deployment identity")
        _hash(self.queue)

    @property
    def key(self):
        return _digest(
            "measurement.pilot",
            (self, order(), SEED, CPU, SIBLING, WARMUP, REPEATS, COUNTS, CLOCK_READS, WALL_SECONDS),
        )

    def condition(self, backend, partition):
        if backend not in BACKENDS or partition not in PARTITIONS:
            raise ValueError("unknown measurement condition")
        return "measured-v1." + _digest("measurement.condition", (self.key, backend, partition))


@dataclass(frozen=True)
class Clock(_Node):
    """Native CLOCK_MONOTONIC_RAW tick sizes in nanoseconds."""

    reported_ns: int
    observed_ns: int
    reads: int

    def _check(self):
        if self.reads != CLOCK_READS or min(self.reported_ns, self.observed_ns) < 1:
            raise ValueError("unresolved timer or incorrect read budget")

    @property
    def threshold_ns(self):
        return RESOLUTION_TICKS * max(self.reported_ns, self.observed_ns)


@dataclass(frozen=True)
class Block(_Node):
    """The elapsed interval excludes both placement checks and buffer preparation."""

    number: int
    elapsed_ns: int
    cpu_before: int
    cpu_after: int
    pinned_before: bool
    pinned_after: bool
    status: int
    sibling_ticks: int
    switches: int

    def validate(self, number, threshold_ns=0, *, counts=COUNTS):
        if type(number) is not int or self.number != number or number not in counts:
            raise ValueError("unexpected block length")
        if (
            not self.pinned_before
            or not self.pinned_after
            or self.cpu_before != CPU
            or self.cpu_after != CPU
        ):
            raise ValueError("unknown placement or migration")
        if self.status:
            raise ValueError("native launch failure")
        if self.sibling_ticks or self.switches:
            raise ValueError("competing work on reserved core")
        if self.elapsed_ns <= threshold_ns:
            raise ValueError("insufficient timer resolution")


def choose_count(clock, blocks):
    """Accept the first qualifying count and reject retries, skips and extra blocks."""
    if len(blocks) > len(COUNTS):
        raise ValueError("calibration sequence exceeds budget")
    for i, block in enumerate(blocks):
        if block.number != COUNTS[i]:
            raise ValueError("invalid calibration sequence")
        block.validate(COUNTS[i])
        if block.elapsed_ns > clock.threshold_ns:
            if i + 1 != len(blocks):
                raise ValueError("calibration should have stopped")
            return block.number
    if len(blocks) == len(COUNTS):
        raise ValueError("insufficient timer resolution at maximum count")
    return None


@dataclass(frozen=True)
class Observation(_Document):
    """Only complete checked blocks can be converted to native record samples."""

    item: str
    binary: str
    number: int
    blocks: Tuple[Block, ...]
    before: bool
    after: bool
    version: int = VERSION

    def _check(self):
        super()._check()
        _hash(self.binary)
        if self.item not in {o.key for o in order()} or self.number not in COUNTS:
            raise ValueError("unknown item or count")
        if len(self.blocks) > WARMUP + REPEATS:
            raise ValueError("repeat budget exceeded")

    def samples(self, clock):
        if not self.before or not self.after or len(self.blocks) != WARMUP + REPEATS:
            raise ValueError("incomplete correctness or repeat evidence")
        for i, block in enumerate(self.blocks):
            block.validate(self.number, clock.threshold_ns if i >= WARMUP else 0)
        return tuple(b.elapsed_ns / (self.number * 1e9) for b in self.blocks[WARMUP:])
