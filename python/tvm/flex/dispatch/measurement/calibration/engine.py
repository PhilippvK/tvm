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

"""One untimed preflight and one separately admitted six-anchor window."""

from pathlib import Path
import time

from tvm.flex._schema import canonical_json

from .. import host, protocol as p, workers, workspace as w
from . import deployment as dep, rules, worker


def remaining(begin, seconds, *, now=None):
    now = time.monotonic_ns() if now is None else now
    left = begin + rules.WALL_SECONDS * 10 ** 9 - now
    if left <= 0:
        raise TimeoutError("calibration wall limit exhausted")
    return min(seconds, left / 10 ** 9)


def _step(root, begin, process, item, phase, expected=None):
    folder = worker.step(root, item, phase)
    folder.mkdir()
    build = phase == "build"
    request = dict(
        item=item.key, phase=phase, binary=None if build else w.binary(root, item).sha256
    )
    w.save(folder / "request.json", request)
    start = time.monotonic_ns()
    w.save(folder / "begin.json", dict(start_ns=start))
    limit = p.BUILD_SECONDS if build else p.OBSERVATION_SECONDS
    if build:
        result = process.call(dep.build, root, item, seconds=remaining(begin, limit))
        identity = dep.program_identity(root, item)
        if identity["binary"] != result or (
            expected and canonical_json(identity) != canonical_json(expected)
        ):
            raise ValueError("anchor differs from preflight")
    else:
        result = process.call(worker.execute, root, item, phase, seconds=remaining(begin, limit))
    stop = time.monotonic_ns()
    if stop - start > limit * 10 ** 9:
        raise TimeoutError(f"{phase} wall limit exhausted")
    remaining(begin, rules.WALL_SECONDS, now=stop)
    w.save(folder / "end.json", dict(stop_ns=stop))
    return result


def _run(root, begin, allowed, proof=None):
    with workers.Process(pinned=True) as process:
        startup = process.call(dep.start, root, seconds=remaining(begin, p.BUILD_SECONDS))
        if startup["mask"] != (p.CPU,):
            raise ValueError("unexpected worker placement")
        w.save(root / "worker.json", startup)
        with workers.Process() as compiler:
            for item in rules.ANCHORS:
                expected = proof["programs"][item.key] if proof else None
                _step(root, begin, compiler, item, "build", expected)
        if proof is None:
            for item in rules.ANCHORS:
                _step(root, begin, process, item, "check")
            return

        reading = host.probe(allowed)
        w.save(root / "before-clock.json", reading)
        reading.require()
        process.call(worker.clock, root, seconds=remaining(begin, p.OBSERVATION_SECONDS))
        for item in rules.ANCHORS:
            value = _step(root, begin, process, item, "probe")
            if value.status == "frozen":
                _step(root, begin, process, item, "verify")
            elif value.status != "exhausted":
                raise ValueError("unexpected calibration decision")


def preflight(base, fixture):
    """Build and invoke each anchor exactly once without sampling the native clock."""
    base = Path(base).resolve()
    root = base / "preflight"
    if root.exists() or (base / "measured").exists():
        raise FileExistsError("calibration setup already consumed")
    with host.reserve(base) as allowed:
        tools = host.toolchain()
        host.require_policy(tools)
        root.mkdir()
        begin = time.monotonic_ns()
        dep.initialize(root, dep.contract(tools), fixture)
        _run(root, begin, allowed)
        return dep.verify(root, tools, publish=True)


def launch(base, fixture, *, identity=None):
    """Admission failure consumes nothing. Directory creation consumes the entire allowance."""
    base = Path(base).resolve()
    root = base / "measured"
    if root.exists() or root.is_symlink():
        raise FileExistsError("calibration window already consumed")
    if not (base / "preflight" / "proof.json").is_file():
        raise FileNotFoundError("missing calibration preflight")
    with host.reserve(base) as allowed:
        tools = host.toolchain()
        proof = dep.verify(base / "preflight", tools)
        if identity is not None and proof["identity"] != identity:
            raise ValueError("different preflight identity")
        reading = host.probe(allowed)
        reading.require()
        begin = time.monotonic_ns()
        root.mkdir()
        stopped = None
        try:
            domain = dep.contract(tools, reading, proof, begin)
            dep.initialize(root, domain, fixture, proof)
            _run(root, begin, allowed, proof)
            remaining(begin, rules.WALL_SECONDS)
        except BaseException as err:
            stopped = f"{type(err).__name__} {str(err)[-1024:]}"
            raise
        finally:
            evidence = dep.files(root, "end.json")
            w.save(
                root / "end.json",
                dict(stopped=stopped, begin_ns=begin, stop_ns=time.monotonic_ns(), files=evidence),
            )
    return root
