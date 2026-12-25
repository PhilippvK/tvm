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

"""Checked local measurements for a serial FLEX queue. No RPC, CRT or cross builds."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import tvm
from tvm import relay
from tvm.contrib.popen_pool import PopenWorker

from ...intrin.harness import _Guarded, _host
from ..model import _Document, VERSION
from ..validation.protocol import Case, check
from ..validation.study import _host_config


@dataclass(frozen=True)
class Options(_Document):
    """Fixed TVM time evaluator settings, with a separate worker deadline per phase."""

    number: int = 10
    repeat: int = 1
    min_repeat_ms: int = 0
    timeout: int = 10
    version: int = VERSION

    def _check(self):
        super()._check()
        if min(self.repeat, self.number, self.timeout) < 1 or self.min_repeat_ms < 0:
            raise ValueError(
                "positive number, repeat and timeout, nonnegative min-repeat-ms required"
            )


def protocol(ex, options):
    """Freeze the measurement contract independently of the model's extraction settings."""
    _host(ex.target)
    if ex.deployment or any(t.execution.threads != 1 for t in ex.study.tasks):
        raise ValueError("FLEX live local runner requires serial host tasks")
    contract = dict(
        boundary="scheduled-call-v1",
        mode="local",
        workers=1,
        compiler=_host_config(ex),
        timer=options.to_dict(),
        oracle="unscheduled-task-v1",
        seed=71,
        rtol=1e-5,
        atol=1e-6,
    )
    if ex.generation and ex.generation.config.evolutionary:
        from importlib.metadata import version

        contract["search"] = dict(
            algorithm="llvm-xgb-v1",
            xgboost=version("xgboost"),
            numpy=np.__version__,
            sampler="mass-descending-v1",
        )
    return contract


def _arguments(ex, task):
    link = next(link for link in ex.links if link.task == task)
    live = ex.source.preserved[link.calls[0]]
    primitive = ex._primitives[link.variant, live]
    prim = ex.tasks[task].dispatched[0]["main"]
    if len(primitive.arguments) + 1 != len(prim.params):
        raise ValueError("expected one output following the task inputs")
    rng = np.random.default_rng(71)
    args = []
    for param, expr in zip(prim.params, (*primitive.arguments, None)):
        buf = prim.buffer_map[param]
        shape = tuple(int(i) for i in buf.shape)
        dtype = str(buf.dtype)
        if isinstance(expr, relay.Constant):
            value = expr.data.numpy()
            if value.shape != shape or value.dtype.name != dtype:
                raise ValueError("constant differs from physical argument")
        elif expr is None:
            value = np.zeros(shape, dtype=dtype)
        elif dtype == "float32":
            value = rng.uniform(-1, 1, size=shape).astype(dtype)
        elif dtype in ("int8", "uint8", "int32"):
            value = rng.integers(0 if dtype == "uint8" else -8, 9, size=shape, dtype=dtype)
        else:
            raise ValueError(f"unsupported input type {dtype}")
        args.append(value)
    return args


def _compile(mod, target, config, path):
    with tvm.transform.PassContext(opt_level=0, config=config):
        lib = tvm.build(mod, target=target)
    lib.export_library(path, cc="gcc", options=["-O3"])


def _reference(mod, target, config, path, values):
    _compile(mod, target, config, path)
    module = tvm.runtime.load_module(path)
    arrays = [tvm.nd.array(x) for x in values]
    module["main"](*arrays)
    return arrays[-1].numpy()


def _measure(path, case, options, require_serial=False):
    if require_serial and tvm.runtime.num_threads() != 1:
        raise ValueError("set TVM_NUM_THREADS=1 before measuring the LLVM host contract")
    lib = tvm.runtime.load_module(path)
    func = lib["main"]

    def invoke(*args):
        func(*(tvm.nd.from_dlpack(x) for x in args))

    validation = check(case, invoke)
    if not validation.ok:
        raise ValueError(f"correctness check failed: {validation.reason}")
    buffers = [_Guarded(x) for x in case.inputs + case.outputs]
    args = [tvm.nd.from_dlpack(buf.view) for buf in buffers]
    evaluate = lib.time_evaluator(
        "main",
        tvm.cpu(),
        number=options.number,
        repeat=options.repeat,
        min_repeat_ms=options.min_repeat_ms,
    )
    times = tuple(evaluate(*args).results)
    for buf in buffers:
        buf.verify()
    for arg, original in zip(buffers, case.inputs):
        if arg.view.tobytes() != original.tobytes():
            raise ValueError("input modified during timing")
    np.testing.assert_allclose(
        buffers[-1].view,
        case.outputs[0],
        rtol=1e-5 if case.outputs[0].dtype == np.float32 else 0,
        atol=1e-6 if case.outputs[0].dtype == np.float32 else 0,
    )
    if len(times) != options.repeat or any(not isfinite(t) or t <= 0 for t in times):
        raise ValueError("invalid native timer samples")
    return times


def elapsed(start):
    """Elapsed wall time in microseconds."""
    return (perf_counter_ns() - start) / 1000


class Worker:
    """Isolate generated code and charge reference preparation separately from kernel latency."""

    def __init__(self, ex, directory, options):
        self.ex = ex
        self.options = options
        self.directory = Path(directory)
        self.worker = PopenWorker()
        self.cases = {}
        self.index = 0

    def _call(self, func, *args):
        self.worker.send(func, args=args, timeout=self.options.timeout)
        return self.worker.recv()

    def build(self, task, mod):
        self.index += 1
        config = dict(self.ex.config)
        if task not in self.cases:
            arrays = _arguments(self.ex, task)
            reference = self.ex.tasks[task].dispatched[0]
            y = self._call(
                _reference,
                reference,
                self.ex.target,
                config,
                str(self.directory / f"ref{self.index}.so"),
                arrays,
            )
            self.cases[task] = Case(tuple(arrays[:-1]), (y,))
        path = str(self.directory / f"candidate{self.index}.so")
        self._call(_compile, mod, self.ex.target, config, path)
        return path

    def measure(self, task, path):
        require_serial = bool(self.ex.generation and self.ex.generation.config.evolutionary)
        return self._call(_measure, path, self.cases[task], self.options, require_serial)

    def close(self):
        self.worker.kill()
