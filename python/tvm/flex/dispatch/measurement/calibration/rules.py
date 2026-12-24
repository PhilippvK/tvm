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

"""Fixed six-anchor experiment. No selection, retuning or pilot record conversion."""

from dataclasses import dataclass
import json

from tvm.flex._schema import canonical_json

from ...model import _Node
from .. import protocol as p
from ..sampling import _emit

ANCHORS = tuple(
    p.anchor(backend, boundary)
    for boundary, backends in (
        ("tile", ("c", "llvm")),
        ("scheduled", ("llvm", "c")),
        ("graph", ("llvm", "c")),
    )
    for backend in backends
)
COUNTS = p.NATIVE_COUNTS
PROBES = 3
MARGIN = 2
WALL_SECONDS = 900


def limits():
    n = len(ANCHORS)
    blocks = p.WARMUP + p.REPEATS
    return dict(
        calls=n * (PROBES * sum(COUNTS) + blocks * max(COUNTS) + 2),
        blocks=n * (PROBES * len(COUNTS) + blocks),
        builds=n,
        bridges=1,
        wall_seconds=WALL_SECONDS,
    )


def specification():
    """Commit these decisions to every calibration deployment and preflight."""
    return dict(
        version="calibration-v1",
        order=tuple(item.key for item in ANCHORS),
        counts=COUNTS,
        probes=PROBES,
        margin=MARGIN,
        resolution_ticks=p.RESOLUTION_TICKS,
        clock_reads=p.CLOCK_READS,
        warmup=p.WARMUP,
        repeats=p.REPEATS,
        cpu=p.CPU,
        sibling=p.SIBLING,
        limits=limits(),
        build_seconds=p.BUILD_SECONDS,
        phase_seconds=p.OBSERVATION_SECONDS,
        clock="CLOCK_MONOTONIC_RAW",
    )


@dataclass(frozen=True)
class Decision(_Node):
    """Minimum across the chosen triplet or the verification repeats, excluding warmups."""

    status: str
    count: int
    minimum_ns: int


def _evaluate(clock, count, take):
    """Consume exactly the same requests from live execution or the read-only transcript."""
    threshold = clock.threshold_ns
    if count is None:
        for n in COUNTS:
            # Always finish the triplet, even after a short probe.
            smallest = min(take("probe", n) for _ in range(PROBES))
            if smallest > MARGIN * threshold:
                return Decision("frozen", n, smallest)
        return Decision("exhausted", 0, 0)
    take("before", 1)
    for _ in range(p.WARMUP):
        take("warmup", count)
    smallest = None
    for _ in range(p.REPEATS):
        ns = take("repeat", count)
        smallest = min(smallest, ns) if smallest is not None else ns
        if ns <= threshold:
            return Decision("short", count, smallest)
    take("after", 1)
    return Decision("passed", count, smallest)


def _header(item, digest, clock, count):
    if item not in ANCHORS or (
        count is not None and (type(count) is not int or count not in COUNTS)
    ):
        raise ValueError("unexpected calibration anchor or frozen count")
    return dict(item=item.key, binary=digest, clock=clock, count=count)


def run(path, item, digest, clock, call, count=None):
    """Flush debits before execution. Verify short blocks whenever placement and launch allow."""
    header = _header(item, digest, clock, count)
    with path.open("x") as stream:
        _emit(stream, "anchor", **header)

        def take(phase, n):
            _emit(stream, "debit", phase=phase, number=n)
            if phase in ("before", "after"):
                call.check()
                _emit(stream, "verified", phase=phase)
                return None
            block = call.measure(n)
            _emit(stream, "raw", block=block)
            block.validate(n, counts=COUNTS)
            call.batch.verify(n)
            _emit(stream, "verified", phase=phase)
            return block.elapsed_ns

        return _evaluate(clock, count, take)


def replay(path, item, digest, clock, count=None):
    """Reject missing, reordered or excess events, changed counts and incomplete checks."""
    blocks = []
    with path.open() as stream:

        def require(event, **fields):
            if stream.readline() != canonical_json(dict(event=event, **fields)) + "\n":
                raise ValueError(f"expected {event} for {item.key}")

        def take(phase, n):
            require("debit", phase=phase, number=n)
            if phase in ("before", "after"):
                require("verified", phase=phase)
                return None
            row = stream.readline()
            try:
                block = p.Block(**json.loads(row)["block"])
            except (TypeError, KeyError, ValueError) as err:
                raise ValueError("missing or malformed block") from err
            if row != canonical_json(dict(event="raw", block=block)) + "\n":
                raise ValueError("noncanonical raw event")
            block.validate(n, counts=COUNTS)
            require("verified", phase=phase)
            blocks.append(block)
            return block.elapsed_ns

        require("anchor", **_header(item, digest, clock, count))
        value = _evaluate(clock, count, take)
        if stream.read(1):
            raise ValueError("extra events after terminal decision")
    return value, tuple(blocks)


def journal(path):
    """Count complete flushed debits even if the worker died during the next write."""
    total = 0
    events = []
    truncated = False
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                truncated = True
                break
            event = json.loads(line)
            if event["event"] == "debit":
                n = event["number"]
                if type(n) is not int or n not in COUNTS:
                    raise ValueError("invalid debit")
                total += n
            events.append(event)
    return total, events, truncated
