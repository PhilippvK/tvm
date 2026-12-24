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

"""Linux host and toolchain evidence for the approved single-worker experiment."""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Tuple

import tvm

from ..model import _Node
from . import native, protocol as p

MODEL = "Intel(R) Core(TM) i9-10980XE CPU @ 3.00GHz"
THREADS = (
    "TVM_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
SYS = Path("/sys/devices/system/cpu")
CORE = SYS / f"cpu{p.CPU}"
PAIR = {p.CPU, p.SIBLING}


@dataclass(frozen=True)
class Admission(_Node):
    """Sampled busy ticks include user, system, interrupts and stolen time."""

    cpus: Tuple[int, ...]
    siblings: Tuple[int, ...]
    model: str
    gcc: str
    llvm: str
    governor: str
    no_turbo: str
    available_kib: int
    sample_ticks: int
    target_ticks: int
    sibling_ticks: int

    def require(self):
        if not PAIR < set(self.cpus) or self.siblings != tuple(sorted(PAIR)):
            raise ValueError("unavailable worker, coordinator or sibling")
        if (self.model, self.gcc, self.llvm) != (MODEL, "9.4.0", "18.1.8"):
            raise ValueError("unapproved CPU or toolchain")
        if self.governor != "powersave" or self.no_turbo != "0" or self.available_kib <= 0:
            raise ValueError("unknown or changed governor, boost or memory")
        if self.sample_ticks <= 0 or self.target_ticks or self.sibling_ticks:
            raise ValueError("idle core condition not established")


def _read(path):
    return path.read_text().strip()


def _gcc():
    return subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip()


def _busy():
    values = {}
    for line in Path("/proc/stat").read_text().splitlines():
        cpu, *raw = line.split()
        if cpu in (f"cpu{p.CPU}", f"cpu{p.SIBLING}"):
            ticks = list(map(int, raw[:8]))
            if len(ticks) != 8:
                raise ValueError("missing CPU accounting")
            values[int(cpu[3:])] = (sum(ticks), sum(ticks) - ticks[3] - ticks[4])
    return values


def policy():
    """Snapshot frequency constraints without modifying machine-wide state."""
    return {
        name: _read(CORE / "cpufreq" / name)
        for name in ("scaling_driver", "scaling_governor", "scaling_min_freq", "scaling_max_freq")
    } | {"no_turbo": _read(SYS / "intel_pstate/no_turbo")}


def probe(allowed=None):
    """Sample both logical CPUs while the caller runs elsewhere. No benchmark calls."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("unapproved host")
    cpus = tuple(sorted(os.sched_getaffinity(0) if allowed is None else allowed))
    info = next(
        row.split(":", 1)[1].strip()
        for row in Path("/proc/cpuinfo").read_text().splitlines()
        if row.startswith("model name")
    )
    available = next(
        int(row.split()[1])
        for row in Path("/proc/meminfo").read_text().splitlines()
        if row.startswith("MemAvailable:")
    )
    siblings = tuple(map(int, _read(CORE / "topology/thread_siblings_list").split(",")))
    config = policy()
    start = _busy()
    time.sleep(2)
    end = _busy()
    totals = [end[c][0] - start[c][0] for c in PAIR]
    return Admission(
        cpus,
        siblings,
        info,
        _gcc(),
        str(tvm.support.libinfo()["LLVM_VERSION"]),
        config["scaling_governor"],
        config["no_turbo"],
        available,
        min(totals),
        *(end[c][1] - start[c][1] for c in (p.CPU, p.SIBLING)),
    )


@contextmanager
def reserve(root):
    """Serialize cooperating launches and keep coordinator children off the measured core.

    This advisory lock cannot displace other users. Admission and observation checks still
    apply. Only the calling thread's affinity is changed, and restored even on failure.
    """
    with (Path(root) / "pilot.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise ValueError("pilot already reserved") from err
        allowed = os.sched_getaffinity(0)
        if not PAIR < allowed:
            raise ValueError("missing required CPU affinity")
        try:
            os.sched_setaffinity(0, allowed - PAIR)
            yield allowed
        finally:
            os.sched_setaffinity(0, allowed)


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def toolchain():
    """Bind the loaded library, Python implementation, flags and native bridge source."""
    info = tvm.support.libinfo()
    root = Path(__file__).resolve().parents[2]
    sources = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        sources.update(f"{path.relative_to(root)}:{_sha(path)}\n".encode())
    return {
        "compiler_revision": str(info["GIT_COMMIT_HASH"]),
        "libtvm": _sha(tvm._ffi.base._LIB._name),
        "flex": sources.hexdigest(),
        "native_source": hashlib.sha256(native.SOURCE.encode()).hexdigest(),
        "gcc": _gcc(),
        "gcc_binary": _sha(shutil.which("gcc")),
        "gcc_flags": ("-O3",),
        "clang": subprocess.check_output(["clang-18", "--version"], text=True).splitlines()[0],
        "clang_binary": _sha(shutil.which("clang-18")),
        "llvm": str(info["LLVM_VERSION"]),
        "llvm_opt_level": "TVM target default (aggressive)",
        "python": platform.python_version(),
        "kernel": platform.release(),
        "libc": platform.libc_ver(),
        "threads": {key: os.environ.get(key) for key in THREADS},
        "tvm_bind_threads": os.environ.get("TVM_BIND_THREADS"),
    }


def require_policy(tools):
    """The pilot owns placement. Do not let the TVM pool replace the inherited mask."""
    if tools.get("tvm_bind_threads") != "0":
        raise ValueError("worker requires TVM_BIND_THREADS=0 before importing TVM")
    if any(tools["threads"].get(key) != "1" for key in THREADS):
        raise ValueError("worker requires single-thread execution")


def assert_worker():
    """The first runtime thread-count query can initialize and bind the local pool."""
    require_policy({"tvm_bind_threads": os.environ.get("TVM_BIND_THREADS"), "threads": os.environ})
    before = os.sched_getaffinity(0)
    if before != {p.CPU}:
        raise ValueError(
            f"worker affinity before pool check {sorted(before)}, expected CPU {p.CPU}"
        )
    count = tvm.runtime.num_threads()
    after = os.sched_getaffinity(0)
    if after != before:
        raise ValueError(f"worker affinity changed from {sorted(before)} to {sorted(after)}")
    if count != 1:
        raise ValueError(f"worker runtime thread count {count}, expected one")
