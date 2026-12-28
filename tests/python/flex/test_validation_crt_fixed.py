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

"""A fixed CRT choice can be checked without synthetic tuning evidence."""

from dataclasses import replace

import numpy as np
import pytest
from tvm.flex.dispatch import validation as v

from test_crt_qacc import menu_for, extract, option
from test_crt_qnn import choose, conv


def candidate(tmp_path, axis, launch):
    mod, x, y = conv(3, 3, 1, (1, 1, 1, 1), -13, n=16)
    menu = menu_for(mod)
    impl = (
        option(menu, axis, launch)
        if axis
        else next(
            replace(i, fuse="bias_requantize")
            for i in menu.per_call["call0"]
            if i.crt.method == "local" and i.crt.kernel == "pie_i8_dot16" and i.crt.launch == launch
        )
    )
    ex = extract(tmp_path, mod, menu, [impl])
    return ex, choose(ex)[1], v.Case((x,), (y,))


@pytest.mark.parametrize("axis,launch", [("positions", 2), ("channels", 0), (None, 1)])
def test_fixed_candidate_preflight(tmp_path, axis, launch):
    ex, mapping, case = candidate(tmp_path, axis, launch)
    archive = tmp_path / "model.tar"
    checked = v.verify_crt_candidate(ex, mapping, case, mlf=archive)
    assert checked.launches == ((launch,) if launch else ())
    assert checked.crt.packed_bytes == 16 * (27 if axis else 32)
    assert checked.crt.symbols or checked.crt.absent_static_symbols
    assert checked.manifest.invocations[0].task == mapping["call0"]
    assert archive.is_file()
    with pytest.raises(ValueError, match="exists"):
        v.verify_crt_candidate(ex, mapping, case, mlf=archive)


def test_failed_checks_do_not_publish(tmp_path):
    ex, mapping, case = candidate(tmp_path, "positions", 2)
    archive = tmp_path / "model.tar"
    wrong = np.array(case.outputs[0])
    wrong.flat[-1] ^= 1
    with pytest.raises(ValueError, match="CRT .*output"):
        v.verify_crt_candidate(ex, mapping, replace(case, outputs=(wrong,)), mlf=archive)
    assert not archive.exists()
    with pytest.raises(ValueError, match="argument"):
        v.verify_crt_candidate(ex, mapping, case, protocol=v.Protocol(max_argument_bytes=1))
    with pytest.raises(ValueError, match="inputs"):
        v.verify_crt_candidate(ex, mapping, replace(case, inputs=()))


def test_wrong_worker_width_fails_before_publication(tmp_path, monkeypatch):
    from tvm.flex.dispatch.validation import fixed

    ex, mapping, case = candidate(tmp_path, "positions", 2)
    original = fixed.launch_shim
    monkeypatch.setattr(fixed, "launch_shim", lambda shim, _: original(shim, (1,)))
    with pytest.raises(ValueError, match="CRT launch"):
        v.verify_crt_candidate(ex, mapping, case)


def test_only_c_tail_padding_is_allowed(monkeypatch):
    from tvm.flex.dispatch.validation import crt as linker

    fields = """static const struct global_const_workspace {
  int8_t c[17] __attribute__((aligned(16))); // 17 bytes, aligned offset: 0
} global_const_workspace = {"""

    def check(size, logical, blob):
        return linker._storage(
            {blob: len(blob)}, None, {"global_const_workspace": size}, logical, 1, fields
        )

    monkeypatch.setattr(linker, "_constants", lambda *args: b"W" * 17 + bytes(15))
    assert check(32, 17, b"W" * 17) == 17
    with pytest.raises(ValueError, match="linked constants"):
        check(32, 18, b"W")
    with pytest.raises(ValueError, match="linked constants"):
        check(33, 17, b"W")
    with pytest.raises(ValueError, match="offline"):
        check(32, 17, bytes(4))


def test_named_aot_output_is_checked_against_relay(tmp_path):
    """The TFLite frontend can preserve the classifier's actual output name."""
    from test_crt_qnn import crt, dense_chain, graph

    mod, x, y = dense_chain()
    mod["main"] = mod["main"].with_attr("output_tensor_names", ["Identity_int8"])
    ex = graph(tmp_path, mod, crt())
    _, tasks = choose(ex)
    checked = v.verify_crt_candidate(ex, tasks, v.Case((x,), (y,)))
    assert checked.crt.outputs == ("Identity_int8",)
