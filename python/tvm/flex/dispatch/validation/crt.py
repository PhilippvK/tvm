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

"""Audit one freshly generated C AOT package, linking its sources unmodified on the host."""

import ctypes
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile

from .protocol import Case, check
from .verify import CRTReport, run_worker


_ENTRY = "tvmgen_default_run"


def _metadata(archive, root):
    """Extract only generated host sources and their headers into a fresh directory."""
    with tarfile.open(archive, "r") as package:
        for member in package:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("invalid MLF member")
            if member.isdir():
                continue
            if name != PurePosixPath("metadata.json") and not (
                name.suffix in (".h", ".c")
                and str(name).startswith(
                    ("codegen/host/include/", "codegen/host/src/", "runtime/include/")
                )
            ):
                continue
            if not member.isfile():
                raise ValueError("expected a regular MLF file")
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(package.extractfile(member).read())
    meta = json.loads((root / "metadata.json").read_text())
    module = meta["modules"]["default"]
    if module["executors"] != ["aot"] or module["style"] != "full-model":
        raise ValueError("expected an AOT full-model package")
    return module["memory"]["functions"]


def _ports(table, names, values, category):
    expected = {
        name: {"dtype": arr.dtype.name, "size": arr.nbytes}
        for name, arr in zip(names, values, strict=True)
    }
    if table != expected:
        raise ValueError(f"unexpected CRT {category}")


def _shim(interface, case):
    # Both interfaces use distinct guarded allocations, including repeated outputs.
    arrays = case.inputs + case.outputs
    if interface == "c":
        fields = [f"ptr[{i}]" for i in range(len(arrays))]
        n = len(case.inputs)
        return f"""
#include <tvmgen_default.h>
int flex_invoke(void** ptr) {{
  struct tvmgen_default_inputs inputs = {{{", ".join(fields[:n])}}};
  struct tvmgen_default_outputs outputs = {{{", ".join(fields[n:])}}};
  return tvmgen_default_run(&inputs, &outputs);
}}
"""
    # Fill in the real DLTensor shape and dtype, even for packed functions
    # which currently use only the data pointer.
    code = [
        """
#include <tvm/runtime/c_runtime_api.h>
int32_t tvmgen_default_run(TVMValue*, int*, int, TVMValue*, int*, void*);
int flex_invoke(void** ptr) {
  TVMValue result = {0};
  int type = 0;
""",
        f"TVMValue args[{len(arrays)}]; int types[{len(arrays)}];",
    ]
    for i, buf in enumerate(arrays):
        kind = {"f": "kDLFloat", "i": "kDLInt", "u": "kDLUInt"}[buf.dtype.kind]
        shape = ", ".join(map(str, buf.shape)) or "1"
        code.append(
            f"""
  int64_t shape{i}[] = {{{shape}}};
  DLTensor item{i} = {{ptr[{i}], {{kDLCPU, 0}}, {buf.ndim},
      {{{kind}, {buf.itemsize * 8}, 1}}, shape{i}, 0, 0}};
  args[{i}].v_handle = &item{i};
  types[{i}] = kTVMDLTensorHandle;
"""
        )
    code.append(f"return tvmgen_default_run(args, types, {len(arrays)}, &result, &type, 0);\n}}")
    return "\n".join(code)


def _compile(root, interface, case, protocol, launches=None):
    host = root / "codegen/host"
    library = root / "linked.so"
    sources = sorted((host / "src").glob("*.c"))
    # Keep the generated constant section separate for byte-level verification.
    cmd = [
        "gcc",
        "-std=c11",
        "-fPIC",
        "-shared",
        *protocol.flags,
        "-I",
        host / "include",
        "-I",
        root / "runtime/include",
        *sources,
        "-x",
        "c",
        "-",
        "-lm",
        "-Wl,-z,defs",
        "-Wl,--unique=.rodata.tvm",
        "-o",
        library,
    ]
    shim = _shim(interface, case)
    if launches is not None:
        from .fixed import launch_shim

        # Use the generated portable branch and bind our callbacks locally
        # even if the Python process already loaded another TVM runtime.
        cmd[1:1] = ["-DTVM_FLEX_PIE_PORTABLE_TEST=1", "-Wl,-Bsymbolic"]
        shim = launch_shim(shim, launches)
    result = subprocess.run(
        cmd,
        input=shim,
        text=True,
        capture_output=True,
        timeout=protocol.build_timeout_s,
        check=False,
    )
    if result.returncode:
        raise ValueError("CRT host link failed: " + result.stderr[-1024:])
    return library


def _symbols(library, timeout):
    text = subprocess.check_output(
        ["nm", "-S", "--defined-only", library], text=True, timeout=timeout
    )
    return {row[3]: int(row[1], 16) for row in map(str.split, text.splitlines()) if len(row) == 4}


def _constants(library, timeout):
    dest = library.with_suffix(".bin")
    subprocess.run(
        ["objcopy", "-O", "binary", "--only-section=.rodata.tvm", library, dest],
        check=True,
        timeout=timeout,
    )
    return dest.read_bytes()


def _invoke(library, case, protocol):
    func = ctypes.CDLL(str(library)).flex_invoke
    func.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    func.restype = ctypes.c_int
    outputs = []

    def invoke(*args):
        data = (ctypes.c_void_p * len(args))(*(a.ctypes.data for a in args))
        if func(data):
            raise ValueError("CRT launch failed")
        outputs.extend(a.copy() for a in args[len(case.inputs) :])

    status = check(case, invoke, protocol=protocol)
    if not status.ok:
        raise ValueError(f"CRT {status.reason} at argument or output {status.index}")
    return tuple(outputs)


def _storage(packed, library, symbols, expected, timeout, generated):
    size = symbols.get("global_const_workspace", 0)
    if size != expected:
        # MLF ends at the last byte of the final field. GCC pads a C
        # structure to its maximum field alignment. Verify both boundaries
        # and never search the padding for a packed tensor.
        pools = re.findall(
            r"static const struct global_const_workspace \{([^{}]+)\} global_const_workspace",
            generated,
        )
        fields = re.findall(
            r"aligned\((\d+)\)\)\);\s*// (\d+) bytes, aligned offset: (\d+)",
            pools[0] if len(pools) == 1 else "",
        )
        align = max((int(f[0]) for f in fields), default=0)
        if (
            not align
            or sum(map(int, fields[-1][1:])) != expected
            or size != (expected + align - 1) // align * align
        ):
            raise ValueError("linked constants disagree with the MLF")
    if not packed:
        return 0
    data = _constants(library, timeout)
    if len(data) != size or any(payload not in data[:expected] for payload in packed):
        raise ValueError("missing or different offline packed weight")
    return sum(packed.values())


def _check_header(root, inputs, outputs, workspace):
    header = (root / "codegen/host/include/tvmgen_default.h").read_text()
    if not re.search(rf"^#define TVMGEN_DEFAULT_WORKSPACE_SIZE {workspace}$", header, re.M):
        raise ValueError("CRT header workspace differs from the MLF")
    for group, names in (("inputs", inputs), ("outputs", outputs)):
        struct = re.search(r"struct tvmgen_default_" + group + r"\s*\{([^}]*)\}", header)
        if not struct or tuple(re.findall(r"void\*\s+(\w+);", struct[1])) != names:
            raise ValueError(f"unexpected CRT {group} in the C header")


def link(study, factory, matched, archive):
    """Export a new MLF and verify its physical ABI, storage, linkage and actual outputs."""
    tasks = {t.id: t for t in study.planner.extraction.study.tasks}
    packed = {}
    for inv in factory.flex_manifest.invocations:
        if inv.call is not None and tasks[inv.task].packing:
            weight = study.cases[inv.task].inputs[1]
            packed[weight.tobytes()] = weight.nbytes
    names = tuple(p.name_hint for p in study.base._typed["main"].params)
    case = Case(tuple(study.inputs[name] for name in names), study.outputs)
    return link_package(
        study.base, factory, matched, archive, case, study.contract.protocol, packed
    )


def link_package(base, factory, matched, archive, case, protocol, packed, *, launches=None):
    """Audit the exported physical model. Only fixed candidates simulate parallel launches."""
    from tvm.micro import export_model_library_format
    from tvm.micro.model_library_format import _get_outputs_from_ret_type

    export_model_library_format(factory, archive)
    root = Path(archive).parent
    functions = _metadata(archive, root)
    (main,) = functions["main"]
    # MLF JSON object keys are sorted. The model signature determines the ABI.
    signature = base._typed["main"]
    inputs = tuple(p.name_hint for p in signature.params)
    declared = (signature.attrs or {}).get("output_tensor_names")
    outputs = tuple(map(str, _get_outputs_from_ret_type(signature.checked_type.ret_type, declared)))
    if len(outputs) != len(case.outputs) or (declared and len(declared) != len(outputs)):
        raise ValueError("unexpected CRT output count")
    if len(inputs) != len(case.inputs):
        raise ValueError("unexpected CRT inputs")
    _ports(main["inputs"], inputs, case.inputs, "inputs")
    _ports(main["outputs"], outputs, case.outputs, "outputs")
    manifest = factory.flex_manifest
    operators = tuple(i.symbol for i in manifest.invocations)
    if sorted(set(operators)) != sorted(
        f["function_name"] for f in functions["operator_functions"]
    ):
        raise ValueError("CRT operator list differs from the invocation manifest")
    workspace = main["workspace_size_bytes"]
    if protocol.max_workspace_bytes is not None and workspace > protocol.max_workspace_bytes:
        raise ValueError("CRT workspace exceeds the protocol limit")
    interface = str(base.executor.attrs.get("interface-api", "packed"))
    if interface == "c":
        _check_header(root, inputs, outputs, workspace)
    library = _compile(root, interface, case, protocol, launches)
    symbols = _symbols(library, protocol.build_timeout_s)
    kernels = tuple(k.symbol for k in matched)
    # Optimizing GCC may inline and then eliminate static functions. Check
    # their definitions and call sites before linking, and report which
    # names actually survive. Always require the public operator symbols.
    generated = "\n".join(p.read_text() for p in (root / "codegen/host/src").glob("*.c"))
    if any(generated.count(name + "(") < 2 for name in kernels):
        raise ValueError("missing CRT kernel definition or call site")
    absent = tuple(name for name in kernels if name not in symbols)
    missing = set((_ENTRY, *operators)) - symbols.keys()
    optimization = next((f for f in reversed(protocol.flags) if f.startswith("-O")), "-O0")
    if optimization == "-O0":
        missing.update(absent)
    if missing:
        raise ValueError(f"missing linked symbol(s): {sorted(missing)}")
    static = symbols.get("global_workspace", 0)
    if static > workspace:
        raise ValueError("linked static workspace exceeds the MLF bound")
    constants = main["constants_size_bytes"]
    packed = _storage(packed, library, symbols, constants, protocol.build_timeout_s, generated)
    report = CRTReport(
        _ENTRY,
        interface,
        inputs,
        outputs,
        workspace,
        static,
        constants,
        packed,
        tuple(k for k in kernels if k in symbols),
        absent,
        operators,
    )
    return report, run_worker(_invoke, (str(library), case, protocol), protocol)
