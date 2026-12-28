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

"""C AOT and CRT packaging checks with a host-only shim."""

import pytest
from tvm.relay.backend import Runtime, Executor
from tvm.flex.dispatch import validation as v
from validation_fixtures import study, samples


CRT = "c -device=flex_cpu -profile=portable_crt -intrinsics=portable_multi_dotp"


def crt(*, limit=None, packed=False, multiple=False, flags=()):
    return study(
        target=CRT,
        budget=5 if multiple else 2,
        multiple=multiple,
        protocol=v.Protocol(max_workspace_bytes=limit, flags=flags),
        executor=Executor(
            "aot", {"interface-api": "packed" if packed else "c", "unpacked-api": not packed}
        ),
        runtime=Runtime("crt", {"system-lib": packed}),
    )


@pytest.mark.parametrize("packed", [False, True])
def test_aot_linked_symbols_runtime_inputs_and_guards(tmp_path, packed):
    spec = crt(packed=packed)
    folder = tmp_path / "study"
    session = v.Session.create(spec, folder)
    run_case(session)
    archive = tmp_path / "model.tar"
    result = session.verify(mlf=archive)
    assert result.crt.entry_point == "tvmgen_default_run"
    assert result.crt.inputs == ("x",)
    assert result.crt.workspace_bytes >= 0 and result.crt.packed_bytes == 32
    assert len(result.crt.symbols) == 1 and result.outputs == spec.contract.outputs
    assert result.crt.symbols[0] == result.imports[0].symbol
    assert archive.is_file()
    assert v.Session.resume(spec, folder).verify(expected=result) == result
    with pytest.raises(ValueError, match="exists"):
        session.verify(mlf=archive)


def test_direct_interface_rejects_packed_registry():
    with pytest.raises(ValueError, match="registry|system-lib"):
        study(
            target=CRT,
            executor=Executor("aot", {"interface-api": "c", "unpacked-api": True}),
            runtime=Runtime("crt", {"system-lib": True}),
        )


def run_case(session):
    for p in session.planner.plan.initial:
        task = next(t for t in session.planner.extraction.study.tasks if t.id == p.task)
        assert (
            session.step(samples(1 if task.kernel else 6)).status == "completed"
        ), session.outcomes[-1]


def pointwise_spec(limit):
    from validation_fixtures import pointwise

    return pointwise(
        CRT.replace("portable_multi_dotp", "portable_dotp"),
        executor=Executor("aot", {"interface-api": "c", "unpacked-api": True}),
        runtime=Runtime("crt", {"system-lib": False}),
        protocol=v.Protocol(max_workspace_bytes=limit),
    )


@pytest.mark.parametrize("limit", [0, 384])
def test_workspace_limit_checks_main_and_linked_storage(tmp_path, limit):
    session = v.Session.create(pointwise_spec(limit), tmp_path / "study")
    run_case(session)
    dest = tmp_path / "pointwise.tar"
    if not limit:
        with pytest.raises(ValueError, match="workspace exceeds"):
            session.verify(mlf=dest)
        assert not dest.exists()
        return
    result = session.verify(mlf=dest)
    assert result.crt.workspace_bytes == limit
    assert result.crt.static_workspace_bytes == 192
    assert result.crt.packed_bytes == 64 and result.crt.constants_bytes == 192
    assert result.conversions == 2 and len(result.crt.operators) == 4


@pytest.mark.parametrize("packed", [False, True])
def test_repeated_output_port_must_be_materialized(tmp_path, packed):
    spec = crt(multiple=True, packed=packed)
    folder = tmp_path / "study"
    session = v.Session.create(spec, folder)
    run_case(session)
    dest = tmp_path / "aliased.tar"
    result = session.verify(mlf=dest)
    assert result.outputs == spec.contract.outputs
    assert len(result.outputs) == 4 and result.outputs[0] == result.outputs[3]
    assert len(result.manifest.invocations) == len(result.crt.operators) == 3
    assert result.crt.inputs == ("x", "w") and result.crt.packed_bytes == 64
    assert dest.is_file()
    assert v.Session.resume(spec, folder).verify(expected=result) == result


def test_missing_repeated_crt_output_blocks_publication(tmp_path, monkeypatch):
    """Simulate a caller whose last port was left untouched, even when the runner succeeds."""
    from tvm.flex.dispatch.validation import crt as linker

    spec = crt(multiple=True)
    session = v.Session.create(spec, tmp_path / "study")
    run_case(session)
    dest = tmp_path / "unwritten.tar"
    original = linker._shim

    def drop_last(interface, case):
        last = len(case.inputs) + len(case.outputs) - 1
        return f"""
#define flex_invoke real_invoke
{original(interface, case)}
#undef flex_invoke
int flex_invoke(void** ptr) {{
  _Alignas(64) int32_t discard[{case.outputs[-1].size}];
  ptr[{last}] = discard;
  return real_invoke(ptr);
}}
"""

    monkeypatch.setattr(linker, "_shim", drop_last)
    with pytest.raises(ValueError, match="output_mismatch at argument or output 3"):
        session.verify(mlf=dest)
    assert not dest.exists()


def test_linker_checks_are_independent_of_correctness(tmp_path, monkeypatch):
    from tvm.flex.dispatch.validation import crt as linker

    spec = crt()
    session = v.Session.create(spec, tmp_path / "study")
    run_case(session)
    dest = tmp_path / "model.tar"
    original = linker._metadata

    def changed_input(*args):
        data = original(*args)
        data["main"][0]["inputs"]["weight"] = {"size": 32, "dtype": "int8"}
        return data

    with monkeypatch.context() as m:
        m.setattr(linker, "_metadata", changed_input)
        with pytest.raises(ValueError, match="inputs"):
            session.verify(mlf=dest)
    with monkeypatch.context() as m:
        m.setattr(linker, "_constants", lambda *args: bytes(32))
        with pytest.raises(ValueError, match="packed weight"):
            session.verify(mlf=dest)
    with monkeypatch.context() as m:
        m.setattr(linker, "_symbols", lambda *args: {})
        with pytest.raises(ValueError, match="linked symbol"):
            session.verify(mlf=dest)
    assert not dest.exists()


@pytest.mark.parametrize("packed", [False, True])
def test_dynamic_weights_follow_model_parameter_order(tmp_path, packed):
    from compiler_fixtures import extract, one_dense
    from validation_fixtures import dense_data, SERIAL

    base = extract(
        one_dense(dynamic=True),
        target=CRT,
        executor=Executor(
            "aot", {"interface-api": "packed" if packed else "c", "unpacked-api": not packed}
        ),
        runtime=Runtime("crt", {"system-lib": packed}),
    )
    inputs, outputs, cases = dense_data(base)
    inputs["w"] = next(iter(cases.values())).inputs[1]
    spec = v.create(base, inputs=inputs, outputs=outputs, cases=cases, config=SERIAL, budget=1)
    session = v.Session.create(spec, tmp_path / "study")
    run_case(session)
    result = session.verify()
    assert result.crt.inputs == ("x", "w")
    assert result.crt.packed_bytes == result.crt.constants_bytes == 0
    assert not result.crt.symbols and not result.imports


def test_optimized_c_link_reports_static_symbols_separately(tmp_path):
    spec = crt(flags=("-O2",))
    session = v.Session.create(spec, tmp_path / "study")
    run_case(session)
    result = session.verify()
    assert len(result.imports) == 1
    assert set(result.crt.symbols + result.crt.absent_static_symbols) == {result.imports[0].symbol}


def test_host_link_supports_softmax_and_requantize_math(tmp_path):
    """The host CRT validator must resolve libm symbols in complete classifiers."""
    import numpy as np
    from tvm.flex.dispatch.validation.crt import _compile, _invoke

    host = tmp_path / "codegen/host"
    for sub in ("include", "src"):
        (host / sub).mkdir(parents=True)
    (host / "include/tvmgen_default.h").write_text(
        """struct tvmgen_default_inputs { float* x; };
struct tvmgen_default_outputs { float* y; };
int tvmgen_default_run(struct tvmgen_default_inputs*, struct tvmgen_default_outputs*);
"""
    )
    (host / "src/ops.c").write_text(
        """#include <math.h>
#include <tvmgen_default.h>
int tvmgen_default_run(struct tvmgen_default_inputs *p, struct tvmgen_default_outputs *q) {
    *q->y = roundf(expf(*p->x));
    return 0;
}
"""
    )
    case = v.Case((np.array([1.0], "float32"),), (np.array([3.0], "float32"),))
    library = _compile(tmp_path, "c", case, v.Protocol())
    _invoke(str(library), case, v.Protocol())
