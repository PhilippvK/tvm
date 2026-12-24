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

"""Bounded native calls with a durable debit before any kernel can run."""

import os

from tvm.flex._schema import canonical_json
from . import protocol as p
from .records import Calibration


def _emit(stream, event, **fields):
    stream.write(canonical_json({"event": event, **fields}) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _check(stream, call, phase):
    _emit(stream, "debit", phase=phase, number=1)
    call.check()
    _emit(stream, "verified", phase=phase)


def _block(stream, call, number, threshold):
    _emit(stream, "debit", phase="block", number=number)
    block = call.measure(number)
    _emit(stream, "raw", block=block)
    block.validate(number, threshold)
    call.batch.verify(number)
    _emit(stream, "verified", phase="block")
    return block


def calibrate(path, item, binary, call, clock):
    """Stop at the first qualifying count. Verify all calibration outputs in place."""
    if p.anchor(item.backend, item.boundary) != item:
        raise ValueError("unexpected calibration anchor")
    blocks = []
    with path.open("x") as stream:
        _emit(stream, "calibrate", item=item.key, binary=binary.sha256)
        for number in p.COUNTS:
            blocks.append(_block(stream, call, number, 0))
            if p.choose_count(clock, blocks) is not None:
                return Calibration(item, binary.sha256, tuple(blocks))
    raise ValueError("unresolved calibration")


def observe(path, item, binary, call, clock, calibration):
    """Use one frozen inner count and preserve the first failing repeat, if any."""
    if calibration.item.group != item.group or (
        calibration.item == item and calibration.binary != binary.sha256
    ):
        raise ValueError("wrong calibration")
    number = calibration.count(clock)
    with path.open("x") as stream:
        _emit(stream, "observe", item=item.key, binary=binary.sha256)
        _check(stream, call, "before")
        blocks = tuple(
            _block(stream, call, number, 0 if i < p.WARMUP else clock.threshold_ns)
            for i in range(p.WARMUP + p.REPEATS)
        )
        _check(stream, call, "after")
    return p.Observation(item.key, binary.sha256, number, blocks, True, True)


def verify_trace(path, result):
    """Require the uninterrupted sequence, including both independent oracle checks."""
    cal = isinstance(result, Calibration)
    key = result.item.key if cal else result.item
    rows = [dict(event="calibrate" if cal else "observe", item=key, binary=result.binary)]

    def check(phase):
        rows.extend(
            [dict(event="debit", phase=phase, number=1), dict(event="verified", phase=phase)]
        )

    if not cal:
        check("before")
    for block in result.blocks:
        rows.extend(
            [
                dict(event="debit", phase="block", number=block.number),
                dict(event="raw", block=block),
                dict(event="verified", phase="block"),
            ]
        )
    if not cal:
        check("after")
    if path.read_text() != "".join(canonical_json(row) + "\n" for row in rows):
        raise ValueError("raw trace disagrees with observation")
