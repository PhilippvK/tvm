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

"""Untimed checks for parallel launch failures at the microTVM operator and model boundaries."""

from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import tvm
from tvm import relay, te
import tvm.micro
import tvm.testing

FIXTURES = Path(__file__).with_name("parallel_status")


def _crt_flags():
    # Drop unused entry points that would otherwise pull in the entire platform.
    link = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    return [
        "-I",
        Path(tvm.micro.get_microtvm_template_projects("crt")) / "crt_config",
        "-D_POSIX_C_SOURCE=200809L",
        "-ffunction-sections",
        "-fdata-sections",
        link,
    ]


def _compile(tmp_path, driver, sources, *flags):
    crt = Path(tvm.micro.get_standalone_crt_dir())
    exe = tmp_path / "run"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-I",
            crt / "include",
            "-I",
            tmp_path,
            *flags,
            FIXTURES / driver,
            *sources,
            "-o",
            exe,
        ],
        check=True,
    )
    return exe


@tvm.testing.requires_micro
@pytest.mark.parametrize(
    "kind, interface",
    [
        ("c", "packed"),
        ("c", "c"),
        pytest.param("llvm", "packed", marks=tvm.testing.requires_llvm.marks()),
    ],
)
def test_aot_launch_error(tmp_path, kind, interface):
    """The first launch can fail before or after a write. Neither case may run the second op."""
    x = relay.var("x", shape=(13, 16), dtype="float32")
    first = relay.nn.dense(x, relay.const(np.ones((32, 16), "float32")))
    mod = tvm.IRModule.from_expr(relay.nn.dense(first, relay.const(np.ones((16, 32), "float32"))))
    direct = interface == "c"
    executor = relay.backend.Executor("aot", {"interface-api": interface, "unpacked-api": direct})
    runtime = relay.backend.Runtime("crt", {"system-lib": not direct})
    # The LLVM CRT module exports its packed main directly. Keep the two-argument
    # interface there. C's generated run wrapper supplies the USMP pool arguments.
    config = {
        "tir.disable_vectorize": True,
        "tir.aot_preserve_parallel_for": True,
        "tir.usmp.enable": kind == "c",
    }
    with tvm.transform.PassContext(opt_level=3, config=config):
        factory = relay.build(
            mod, target=f"{kind} -num-cores=2", runtime=runtime, executor=executor
        )
    model = tmp_path / "model.tar"
    tvm.micro.export_model_library_format(factory, str(model))
    sources = []
    with tarfile.open(model) as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or path.parts[:2] != ("codegen", "host"):
                continue
            if path.suffix not in (".c", ".h", ".o"):
                continue
            dest = tmp_path / path.name
            dest.write_bytes(archive.extractfile(member).read())
            if path.suffix != ".h":
                sources.append(dest)
    flags = ["-DDIRECT"] if direct else []
    if kind == "llvm":
        flags.append("-DLLVM_PACKED")
    exe = _compile(tmp_path, "aot.c", sources, *flags)
    subprocess.run([exe], check=True)


@tvm.testing.requires_micro
@pytest.mark.parametrize("component", ["serial", "executor"])
def test_crt_callback_status(tmp_path, component):
    """Compile the real CRT code with minimal stand-ins for the model and platform."""
    crt = Path(tvm.micro.get_standalone_crt_dir())
    src = crt / "src/runtime/crt"
    exe = _compile(
        tmp_path,
        "runtime.c",
        [src / "common/crt_backend_api.c", src / "aot_executor/aot_executor.c"],
        *_crt_flags(),
    )
    subprocess.run([exe, component], check=True)


@tvm.testing.requires_micro
@tvm.testing.requires_llvm
@pytest.mark.parametrize("fail", [False, True])
def test_llvm_parallel_barrier(tmp_path, fail):
    """Run a two-phase operator with the serial CRT or a failing barrier."""
    x = te.placeholder((16,), dtype="int32", name="x")
    mid = te.compute(x.shape, lambda i: x[i] + 1, name="mid")
    out = te.compute(x.shape, lambda i: mid[i] * 2, name="out")
    schedule = te.create_schedule(out.op)
    outer, inner = schedule[out].split(out.op.axis[0], nparts=1)
    schedule[mid].compute_at(schedule[out], outer)
    schedule[mid].parallel(mid.op.axis[0])
    schedule[mid].pragma(mid.op.axis[0], "parallel_barrier_when_finish")
    schedule[out].parallel(inner)
    schedule[out].pragma(outer, "parallel_launch_point")
    module = tvm.build(
        schedule,
        [x, out],
        target="llvm",
        name="barrier_op",
        runtime=relay.backend.Runtime("crt", {"system-lib": True}),
    )
    # The system library registry references the operator in the imported object.
    obj = tmp_path / "barrier.o"
    module.imported_modules[0].save(str(obj))
    if fail:
        exe = _compile(tmp_path, "barrier.c", [obj], "-DFAIL_BARRIER")
    else:
        crt = Path(tvm.micro.get_standalone_crt_dir())
        exe = _compile(
            tmp_path,
            "barrier.c",
            [obj, crt / "src/runtime/crt/common/crt_backend_api.c"],
            *_crt_flags(),
        )
    subprocess.run([exe], check=True)
