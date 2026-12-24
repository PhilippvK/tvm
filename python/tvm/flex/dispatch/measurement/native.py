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

"""A native TVM packed-call loop with guarded, pre-staged CPU arguments."""

import ctypes as ct
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import tvm
from tvm._ffi.base import _LIB, raise_last_ffi_error
from tvm._ffi.libinfo import find_include_path
from tvm.flex.intrin.harness import _Guarded

from .protocol import Block, Clock, CLOCK_READS, COUNTS, CPU, SIBLING


# No Python, graph construction, NDArray wrapping, argument staging or allocation
# by the harness in the timed region. The CPU graph's sync is part of each run.
SOURCE = r"""
#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <sys/resource.h>
#include <time.h>
#include <tvm/runtime/c_runtime_api.h>

static int64_t nanos(struct timespec t) {
  return t.tv_sec * INT64_C(1000000000) + t.tv_nsec;
}

static int64_t now(void) {
  struct timespec t;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) return -1;
  return nanos(t);
}

static int pinned(int cpu) {
  cpu_set_t set;
  return !sched_getaffinity(0, sizeof(set), &set) &&
         CPU_COUNT(&set) == 1 && CPU_ISSET(cpu, &set);
}

int measure_clock(int cpu, int n, int64_t *result) {
  struct timespec res;
  if (!pinned(cpu) || sched_getcpu() != cpu ||
      clock_getres(CLOCK_MONOTONIC_RAW, &res)) return -1;
  int64_t prev = now(), best = INT64_MAX;
  if (prev < 0) return -1;
  for (int i = 1; i < n; ++i) {
    int64_t t = now();
    if (t < prev) return -1;
    if (t != prev && t - prev < best) best = t - prev;
    prev = t;
  }
  if (best == INT64_MAX || !pinned(cpu) || sched_getcpu() != cpu) return -1;
  result[0] = nanos(res);
  result[1] = best;
  return 0;
}

int run_block(__typeof__(&TVMFuncCall) invoke, __typeof__(&TVMSynchronize) sync,
              TVMFunctionHandle fn, void **handles, int nargs, int distinct,
              int number, int graph, int timed, int cpu, int64_t *result) {
  if (number < 1 || number > 256 || nargs < 0 || nargs > 3) return -1;
  TVMValue args[256][3], ret;
  int codes[3] = {kTVMNDArrayHandle, kTVMNDArrayHandle, kTVMNDArrayHandle};
  int type = kTVMNullptr;
  for (int i = 0; i < (distinct ? number : 1); ++i) {
    for (int j = 0; j < nargs; ++j) args[i][j].v_handle = handles[i*nargs+j];
  }
  struct rusage before, after;
  int status = 0;
  if (getrusage(RUSAGE_THREAD, &before)) return -1;
  result[1] = sched_getcpu();
  result[3] = pinned(cpu);
  if (timed && (!result[3] || result[1] != cpu)) return -1;
  int64_t start = timed ? now() : 0;
  if (start < 0) return -1;
  for (int i = 0; i < number; ++i) {
    status = invoke(fn, args[distinct ? i : 0], codes, nargs, &ret, &type);
    if (!status && graph) status = sync(kDLCPU, 0, NULL);
    if (status) break;
  }
  int64_t stop = timed ? now() : 0;
  result[2] = sched_getcpu();
  result[4] = pinned(cpu);
  if (getrusage(RUSAGE_THREAD, &after)) return -1;
  result[0] = stop - start;
  result[5] = status;
  result[6] = (after.ru_nivcsw - before.ru_nivcsw) + (after.ru_nvcsw - before.ru_nvcsw);
  return 0;
}
"""


def compile_bridge(path):
    """Use headers from this exact TVM installation and runtime function pointers."""
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-Wl,-z,defs",
            *("-I" + str(p) for p in find_include_path()),
            "-x",
            "c",
            "-",
            "-o",
            str(path),
        ],
        input=SOURCE,
        text=True,
        check=True,
        timeout=60,
    )


def sibling_ticks():
    """Aggregate non-idle scheduler ticks. Absence of ticks is not exclusive ownership."""
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith(f"cpu{SIBLING} "):
            fields = list(map(int, line.split()[1:9]))
            return sum(fields) - fields[3] - fields[4]
    raise ValueError("missing SMT sibling counters")


class Bridge:
    """Load a verified local loop. Library loading is outside the measurement boundary."""

    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        self.lib.measure_clock.argtypes = [ct.c_int, ct.c_int, ct.POINTER(ct.c_int64)]
        self.lib.run_block.argtypes = (
            [ct.c_void_p] * 3
            + [ct.POINTER(ct.c_void_p)]
            + [ct.c_int] * 6
            + [ct.POINTER(ct.c_int64)]
        )

    def resolution(self):
        data = (ct.c_int64 * 2)()
        if self.lib.measure_clock(CPU, CLOCK_READS, data):
            raise ValueError("failed timer or placement check")
        return Clock(data[0], data[1], CLOCK_READS)

    def bind(self, func, batch):
        return Invocation(self, func, batch)


def _same(got, expected):
    return got.dtype == expected.dtype and np.array_equal(got, expected)


class Batch:
    """Guard all physical buffers. Use a distinct accumulator for each tile update."""

    def __init__(self, case, capacity, *, initial=None, heads=None):
        self.case = case
        self.initial = initial
        self.graph = heads is not None
        if capacity not in COUNTS or (initial is None and capacity != 1):
            raise ValueError("invalid batch length")
        if initial is not None and (
            len(case.outputs) != 1
            or initial.shape != case.outputs[0].shape
            or initial.dtype != case.outputs[0].dtype
        ):
            raise ValueError("invalid initial accumulator")
        self.outputs = []
        self.aliases = []
        seen = {}
        if heads is None:
            heads = range(len(case.outputs))
        for head, expected in zip(heads, case.outputs, strict=True):
            if head not in seen:
                seen[head] = len(self.outputs)
                self.outputs.append(expected)
            elif not _same(self.outputs[seen[head]], expected):
                raise ValueError("inconsistent aliased graph output")
            self.aliases.append(seen[head])
        self.aliases = tuple(self.aliases)
        if not self.graph and len(case.inputs) + len(self.outputs) > 3:
            raise ValueError("unsupported physical argument count")
        self.buffers = [
            [_Guarded(x) for x in (*case.inputs, *self.outputs)] for _ in range(capacity)
        ]
        self.arrays = [[tvm.nd.from_dlpack(x.view) for x in row] for row in self.buffers]

    def _rows(self, number):
        if number not in COUNTS or (self.initial is not None and number > len(self.buffers)):
            raise ValueError("invalid block length")
        return self.buffers[:number] if self.initial is not None else self.buffers

    def prepare(self, number):
        for row in self._rows(number):
            for buf, expected in zip(row[len(self.case.inputs) :], self.outputs, strict=True):
                if self.initial is not None:
                    buf.view[...] = self.initial
                else:
                    # Each byte differs from the oracle, including zero-valued outputs.
                    np.bitwise_not(expected.view("uint8"), out=buf.view.view("uint8"))

    def verify(self, number):
        count = len(self.case.inputs)
        for row in self._rows(number):
            for buf in row:
                try:
                    buf.verify()
                except AssertionError as err:
                    raise ValueError("damaged guard bytes") from err
            for buf, expected in zip(row[:count], self.case.inputs, strict=True):
                if not _same(buf.view, expected):
                    raise ValueError("changed input bytes")
            for index, expected in zip(self.aliases, self.case.outputs, strict=True):
                if not _same(row[count + index].view, expected):
                    raise ValueError("incorrect output bytes")


class Invocation:
    """Bind the same function and argument layout for checks and timed blocks."""

    def __init__(self, bridge, func, batch):
        self.bridge, self.func, self.batch = bridge, func, batch
        self.nargs = 0 if batch.graph else len(batch.arrays[0])
        pointers = [ct.cast(a.handle, ct.c_void_p) for row in batch.arrays for a in row]
        self.handles = (ct.c_void_p * len(pointers))(*pointers)
        self.owners = []
        self.reset_ns = 0

    def _call(self, number, timed):
        start = time.perf_counter_ns() if timed else None
        self.batch.prepare(number)
        if timed:
            self.reset_ns += time.perf_counter_ns() - start
        data = (ct.c_int64 * 7)()
        old = sibling_ticks() if timed else 0
        if self.bridge.lib.run_block(
            _LIB.TVMFuncCall,
            _LIB.TVMSynchronize,
            self.func.handle,
            self.handles,
            self.nargs,
            int(self.batch.initial is not None),
            number,
            int(self.batch.graph),
            int(timed),
            CPU,
            data,
        ):
            raise ValueError("native timer or placement failure")
        delta = sibling_ticks() - old if timed else 0
        # The C loop calls the packed ABI directly. Drain its thread-local error,
        # including any retained Python exception, just as a Python PackedFunc does.
        self.last_error = ""
        if data[5]:
            try:
                raise_last_ffi_error()
            except Exception as err:
                self.last_error = str(err)[-1024:]
        return Block(
            number, data[0], data[1], data[2], bool(data[3]), bool(data[4]), data[5], delta, data[6]
        )

    def check(self, number=1):
        block = self._call(number, False)
        if block.status:
            raise ValueError("native launch failure " + self.last_error)
        self.batch.verify(number)

    def measure(self, number):
        return self._call(number, True)


def load_module(path, costs):
    """Charge only the dynamic load here. Binding and buffer costs are separate."""
    started = time.perf_counter_ns() if costs is not None else None
    module = tvm.runtime.load_module(str(path))
    if costs is not None:
        costs["load_ns"] = time.perf_counter_ns() - started
    return module


def graph(bridge, path, case, input_names, graph_json, costs=None):
    """Wire guarded buffers to unique graph entries, including packed constants."""
    from tvm.contrib.graph_executor import GraphModule
    from ..validation import Case

    graph_data = json.loads(graph_json)
    module = load_module(path, costs)
    executor = GraphModule(module["default"](tvm.cpu(0)))
    names = tuple(graph_data["nodes"][i]["name"] for i in graph_data["arg_nodes"])
    constants = tuple(name for name in names if name not in input_names)
    if len(input_names) != len(case.inputs) or not set(input_names).issubset(names):
        raise ValueError("unexpected graph input names")
    params = tuple(executor.get_input(name).numpy() for name in constants)
    case = Case(case.inputs + params, case.outputs)
    heads = [tuple(h) for h in graph_data["heads"]]
    batch = Batch(case, 1, heads=heads)
    arrays = batch.arrays[0]
    for i, name in enumerate((*input_names, *constants)):
        executor.set_input_zero_copy(name, arrays[i])
    for i in range(len(batch.outputs)):
        executor.set_output_zero_copy(batch.aliases.index(i), arrays[len(case.inputs) + i])
    runner = bridge.bind(executor.module["run"], batch)
    runner.owners.extend([module, executor])
    return runner
