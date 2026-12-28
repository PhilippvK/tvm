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

"""Verify fixed C/CRT candidates independently of search and simulated pricing."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Tuple

from ..compiler import Manifest, build_crt_candidate
from ..model import _Node
from .crt import link_package
from .protocol import Case, Protocol
from .study import _imports
from .verify import CRTReport


@dataclass(frozen=True)
class CheckedCandidate(_Node):
    """Host correctness evidence. Launch widths are simulated in one host thread."""

    manifest: Manifest
    crt: CRTReport
    launches: Tuple[int, ...]


def launch_shim(shim, launches):
    """Bind the host shim to the planned widths and execute each worker once in reverse."""
    widths = ", ".join(map(str, (*launches, 0)))
    return (
        shim.replace("int flex_invoke(", "static int call_model(")
        + f"""
#include <tvm/runtime/c_backend_api.h>
static const int widths[] = {{{widths}}};
static unsigned cursor;
static int failed;
int TVMBackendParallelLaunch(FTVMParallelLambda f, void* data, int n) {{
  if (failed || n <= 0 || widths[cursor] != n) return failed = -1;
  ++cursor;
  TVMParallelGroupEnv env = {{.num_task = n}};
  for (int id = n-1; id >= 0; --id)
    if (f(id, &env, data)) return failed = -1;
  return 0;
}}
int flex_invoke(void** ptr) {{
  failed = 0;
  cursor = 0;
  return call_model(ptr) || failed || widths[cursor];
}}
"""
    )


def _requirements(extraction, manifest):
    tasks = {task.id: task for task in extraction.study.tasks}
    selected, launches, packed = set(), [], {}
    for inv in manifest.invocations:
        if inv.call is None:
            continue
        task = tasks[inv.task]
        if task.kernel:
            selected.add(task.kernel.id)
        spec = task.options.get("crt") or task.options.get("crt_residual")
        if spec and spec.get("launch"):
            launches.append(spec["launch"])
        if task.packing:
            link = next(
                item
                for item in extraction.links
                if item.task == task.id and item.calls[0] == inv.call
            )
            weight = extraction.constant_inputs(link)[1]
            if weight is None:
                raise ValueError("fixed CRT verification requires an offline packed weight")
            packed[weight.tobytes()] = weight.nbytes
    matched = tuple(item for item in _imports(extraction) if item.id in selected)
    return matched, tuple(launches), packed


def verify_crt_candidate(
    extraction, tasks, case, *, protocol=None, mlf=None, schedules=None, residual_providers=None
):
    """Build and check a concrete C/CRT model against independent reference outputs.

    Supply a Case in model argument order. Use the same task map as
    build_crt_candidate, repeating a fused task for all covered calls. Optionally
    provide all native CRT schedules keyed by their source call. Link
    the real AOT package on the host with portable reference bodies and explicit
    worker callbacks. This cannot verify ISA execution or actual placement.
    No timing or tuning record is produced. Export only a checked archive.
    """
    if not isinstance(case, Case):
        raise ValueError("supply a model Case")
    if protocol is None:
        protocol = Protocol(flags=("-O2", "-fno-strict-aliasing"))
    if not isinstance(protocol, Protocol):
        raise ValueError("supply a validation Protocol")
    if mlf is not None and Path(mlf).exists():
        raise ValueError("MLF destination already exists")
    size = sum(b.nbytes for b in case.inputs + case.outputs)
    if protocol.max_argument_bytes is not None and size > protocol.max_argument_bytes:
        raise ValueError("argument storage exceeds the protocol limit")
    factory = build_crt_candidate(
        extraction, tasks, schedules=schedules, residual_providers=residual_providers
    )
    manifest = factory.flex_manifest
    matched, launches, packed = _requirements(extraction, manifest)
    with TemporaryDirectory(prefix="flex-crt-") as root:
        archive = Path(root) / "model.tar"
        report, _ = link_package(
            extraction, factory, matched, archive, case, protocol, packed, launches=launches
        )
        if mlf is not None:
            with Path(mlf).open("xb") as dest:
                dest.write(archive.read_bytes())
    return CheckedCandidate(manifest, report, launches)
