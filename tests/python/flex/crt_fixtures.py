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

"""Build a two-worker CRT test profile and inspect exported model code."""

import re
import subprocess
import tarfile

import numpy as np
import tvm
from tvm.flex.dispatch import Resources
from tvm.flex.dispatch import compiler as fc
from tvm.flex.dispatch.compiler.routing import layers
from tvm.flex.intrin import pie
from tvm.relay.backend import Runtime, Executor

K16 = "pie_i8_dot16"
K48 = "pie_i8_sw32_k48"


def extract(tmp_path, mod, options, *, workers=2, **override):
    path = tmp_path / "p4.json"
    entries = [v.entry for v in pie.choices(48) if v.entry]
    path.write_text(pie.profile(entries, workers=workers).to_json())
    target = f"c -device=flex_cpu -profile={path} -intrinsics=pie -num-cores={workers}"
    res = (
        Resources("crt", 2, 128, {"all": (0, 1)}, True)
        if workers == 2
        else Resources("crt", 1, 128)
    )
    kw = dict(
        numerical="signed-int8-acc32",
        toolchain="esp-gcc",
        protocol="p4-test",
        per_call=options,
        resources=res,
        runtime=Runtime("crt", {"system-lib": True}),
        executor=Executor("aot"),
    )
    return fc.extract(mod, target, **{**kw, **override})


def rows(ex):
    return {
        call.id: [t for _, _, t in opts if not t.use_meta_schedule]
        for call, _, opts in layers(ex.assessment.report, ex.study)
    }


def code(tmp_path, factory):
    path = tmp_path / "model.tar"
    tvm.micro.export_model_library_format(factory, str(path))
    with tarfile.open(path) as a:
        return "\n".join(
            a.extractfile(p).read().decode()
            for p in a.getnames()
            if "codegen/host/src/" in p and p.endswith(".c")
        )


def widths(c):
    return list(map(int, re.findall(r"if \(TVMBackendParallelLaunch\([^\n]+, (\d+)\)", c)))


def esp_assembly(tmp_path, factory):
    """Cross-compile the actual MLF C units using the P4 ISA, without hardware loops."""
    import shutil
    import pytest

    gcc = "riscv32-esp-elf-gcc"
    if not shutil.which(gcc):
        pytest.skip("ESP-IDF P4 cross compiler absent")
    path = tmp_path / "model.tar"
    tvm.micro.export_model_library_format(factory, str(path))
    asm = []
    with tarfile.open(path) as a:
        for item in a.getnames():
            if "codegen/host/src/" not in item or not item.endswith(".c"):
                continue
            result = subprocess.run(
                [
                    gcc,
                    "-march=rv32imafc_zicsr_zifencei_zaamo_zalrsc_xespv2p1",
                    "-mabi=ilp32f",
                    "-O3",
                    "-I",
                    tvm.micro.get_standalone_crt_dir() + "/include",
                    "-x",
                    "c",
                    "-S",
                    "-",
                    "-o",
                    "-",
                ],
                input=a.extractfile(item).read(),
                capture_output=True,
                check=True,
            )
            asm.append(result.stdout.decode())
    return "\n".join(asm)


def compiled(tmp_path, factory, x, expected, launch):
    """Run the actual packed C entry with reversed worker order, two input alignments and guards."""
    inputs = x if isinstance(x, tuple) else (x,)
    x = inputs[0]
    assert all(t.shape == x.shape and t.dtype == x.dtype for t in inputs)

    source = code(tmp_path, factory)
    assert widths(source) == ([launch] if launch else [])
    files = []
    with tarfile.open(tmp_path / "model.tar") as model:
        for member in model:
            if "codegen/host/src/" in member.name and member.name.endswith(".c"):
                path = tmp_path / member.name.split("/")[-1]
                path.write_bytes(model.extractfile(member).read())
                files.append(path)
    driver = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <tvm/runtime/c_backend_api.h>
int tvmgen_default_run(TVMValue*,int*,int,TVMValue*,int*,void*);
static int launches;
int TVMBackendParallelLaunch(FTVMParallelLambda f,void* data,int n) {
  TVMParallelGroupEnv env={.num_task=n};
  launches += n;
  for (int id=n-1;id>=0;--id) if (f(id,&env,data)) return -1;
  return 0;
}
int main(void) {
  _Alignas(16) int8_t src[COUNT][IN_BYTES+16],dst[OUT_BYTES+32];
  int64_t in_shape[]={IN_SHAPE}, out_shape[]={OUT_SHAPE};
  for (int off=0;off<=1;++off) {
    memset(dst,0x55,sizeof dst);
    DLTensor input[COUNT];
    TVMValue args[COUNT+1], out;
    int types[COUNT+1], type;
    for (int i=0;i<COUNT;++i) {
      if(fread(src[i]+off,1,IN_BYTES,stdin)!=IN_BYTES) return 1;
      input[i]=(DLTensor){src[i]+off,{kDLCPU,0},RANK,{kDLInt,8,1},in_shape,0,0};
      args[i].v_handle=&input[i];
      types[i]=kTVMDLTensorHandle;
    }
    DLTensor output={dst+16,{kDLCPU,0},RANK,{kDLInt,OUT_BITS,1},out_shape,0,0};
    args[COUNT].v_handle=&output;
    types[COUNT]=kTVMDLTensorHandle;
    launches=0;
    if(tvmgen_default_run(args,types,COUNT+1,&out,&type,NULL) || launches!=LAUNCH) return 2;
    for(int i=0;i<16;++i) if(dst[i]!=0x55 || dst[16+OUT_BYTES+i]!=0x55) return 3;
    if(fwrite(dst+16,1,OUT_BYTES,stdout)!=OUT_BYTES) return 4;
  }
  return 0;
}
"""
    binary = tmp_path / "run"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c11",
            "-fno-strict-aliasing",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-Werror=incompatible-pointer-types",
            "-DTVM_FLEX_PIE_PORTABLE_TEST=1",
            "-DIN_SHAPE=" + ",".join(map(str, x.shape)),
            "-DOUT_SHAPE=" + ",".join(map(str, expected.shape)),
            f"-DCOUNT={len(inputs)}",
            f"-DIN_BYTES={x.nbytes}",
            f"-DOUT_BYTES={expected.nbytes}",
            f"-DOUT_BITS={expected.dtype.itemsize*8}",
            f"-DRANK={x.ndim}",
            f"-DLAUNCH={launch}",
            "-I",
            tvm.micro.get_standalone_crt_dir() + "/include",
            *files,
            "-x",
            "c",
            "-",
            "-o",
            binary,
        ],
        input=driver,
        text=True,
        check=True,
    )
    data = subprocess.run(
        [binary],
        input=b"".join(t.tobytes() for t in inputs) * 2,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    assert len(data) == expected.nbytes * 2
    for actual in np.frombuffer(data, dtype=expected.dtype).reshape(2, *expected.shape):
        np.testing.assert_array_equal(actual, expected)
