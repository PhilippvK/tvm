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

"""Host-only correctness checks with no model, tuning loop, timer or device runner."""

import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import tvm

from ..target import resolve
from .artifact import artifact
from .source import source_code
from .tensorize import register, tensorized_tile


def _host(target):
    state = resolve(target)
    options = state.options
    if (
        state.runtime.mode != "cpp"
        or state.profile.core.isa.arch not in ("portable", "native")
        or any(options.get(field) for field in ("mcpu", "mattr", "march", "mabi"))
        or (
            options.get("mtriple")
            and options["mtriple"] != tvm.target.codegen.llvm_get_system_triple()
        )
    ):
        raise ValueError("the correctness harness requires a plain host CPU target")
    return state


def build_kernel(target, entry_id):
    """Return a direct update(a, b, acc) callable for contiguous host NumPy arrays."""
    state = _host(target)
    imported = artifact(state, entry_id)
    entry = state.profile.catalog.get(entry_id)
    op = entry.instruction.op
    abi = entry.abi
    if state.kind == "llvm":
        compiler = f"clang-{tvm.target.codegen.llvm_version_major()}"
        language, payload = "ir", imported.payload
    else:
        # Export the same C body for ctypes, without its module-local static linkage.
        compiler = "cc"
        language, payload = "c", source_code(entry, imported.symbol, external=True)
    with TemporaryDirectory() as folder:
        path = str(Path(folder) / "kernel.so")
        subprocess.run(
            [
                compiler,
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                "-x",
                language,
                "-",
                "-o",
                path,
            ],
            input=payload,
            text=True,
            check=True,
            timeout=60,
        )
        fn = getattr(ctypes.CDLL(path), imported.symbol)

    def pointer(dtype, shape):
        return np.ctypeslib.ndpointer(dtype, shape=shape, flags=("C_CONTIGUOUS", "ALIGNED"))

    scalar = ctypes.c_float if op.accumulator == "float32" else ctypes.c_int32
    value = abi.passing == "value"
    types = {
        "a": pointer(op.lhs, (op.k,)),
        "b": pointer(op.rhs, (op.n, op.k)),
        "acc": scalar if value else pointer(op.accumulator, (op.n,)),
    }
    fn.argtypes = [types[key] for key in abi.order]
    fn.restype = scalar if value else None

    def update(a, b, acc):
        if (
            acc.shape != (op.n,)
            or acc.dtype != op.accumulator
            or not acc.flags.writeable
            or np.shares_memory(acc, a)
            or np.shares_memory(acc, b)
        ):
            raise ValueError(
                "expected an independent writable accumulator of the declared type and shape"
            )
        params = {"a": a, "b": b, "acc": acc[0].item() if value else acc}
        result = fn(*(params[key] for key in abi.order))
        if value:
            acc[0] = result

    return update


def build_tile(target, entry_id):
    """Return the tensorized TVM PackedFunc for three NDArrays, with in-place accumulation."""
    target = target if isinstance(target, tvm.target.Target) else tvm.target.Target(target)
    binding = register(_host(target), entry_id)
    module = tvm.build(tensorized_tile(binding), target=target)
    if binding.artifact.context.backend == "c":
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "tile.so")
            module.export_library(path, cc="cc", options=["-ffp-contract=off"])
            module = tvm.runtime.load_module(path)
    return module["flex_tile"]


class _Guarded:
    """Own the whole allocation. The interior starts on TVM's 64-byte alignment."""

    def __init__(self, value):
        self.storage = np.full(value.nbytes + 3 * 64, 0xA5, dtype="uint8")
        self.start = 64 + (-self.storage.ctypes.data) % 64
        self.end = self.start + value.nbytes
        self.view = self.storage[self.start : self.end].view(value.dtype).reshape(value.shape)
        self.view[...] = value

    def verify(self):
        if not (
            np.all(self.storage[: self.start] == 0xA5) and np.all(self.storage[self.end :] == 0xA5)
        ):
            raise AssertionError("kernel modified a guard region")


def check_tile(target, entry_id):
    """Check direct and tensorized updates on edge values and return the verified result."""
    target = target if isinstance(target, tvm.target.Target) else tvm.target.Target(target)
    # Validate provider bounds and the host ABI before sizing any buffers.
    direct = build_kernel(target, entry_id)
    scheduled = build_tile(target, entry_id)
    op = resolve(target).profile.catalog.get(entry_id).instruction.op
    values = np.array([-128, 127, -1, 0, 1, -127, 3, 64], dtype=op.lhs)
    if op.lhs == "float32":
        values /= 8
    a = np.resize(values, (op.k,))
    b = np.resize(np.roll(values, -1), (op.n, op.k))
    initial = np.arange(op.n, dtype=op.accumulator) - 17
    expected = initial + b.astype(op.accumulator) @ a.astype(op.accumulator)
    for run, dlpack in ((direct, False), (scheduled, True)):
        buffers = [_Guarded(x) for x in (a, b, initial)]
        args = [buf.view for buf in buffers]
        if dlpack:
            # DLPack shares the actual guarded allocation with TVM.
            run(*(tvm.nd.from_dlpack(x) for x in args))
        else:
            run(*args)
        for buf in buffers:
            buf.verify()
        for source, received in zip((a, b), args[:2]):
            np.testing.assert_array_equal(received, source, err_msg="kernel modified an input")
        np.testing.assert_array_equal(args[2], expected)
    return args[2].copy()
