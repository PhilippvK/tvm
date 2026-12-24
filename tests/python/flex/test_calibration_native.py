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

"""Exercise native staging with an untimed synthetic PackedFunc, never a pilot anchor."""

import ctypes as ct

import numpy as np
import pytest
import tvm
from tvm._ffi.base import _LIB

from tvm.flex.dispatch.measurement import native, protocol as p
from tvm.flex.dispatch.measurement.calibration import rules
from tvm.flex.dispatch.validation import Case


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    path = tmp_path_factory.mktemp("capacity") / "bridge.so"
    native.compile_bridge(path)
    return native.Bridge(path, counts=rules.COUNTS)


def test_native_boundary_and_guarded_rows(bridge):
    initial = np.array([19], dtype="int32")
    case = Case((initial,), (initial + 1,))
    batch = native.Batch(case, 4096, initial=initial, counts=rules.COUNTS)
    assert len({r[-1].view.ctypes.data for r in batch.buffers}) == 4096
    assert all(r[-1].view.ctypes.data % 64 == 0 for r in batch.buffers)
    calls = []

    def update(x, out):
        calls.append(True)
        out.copyfrom(out.numpy() + 1)

    runner = bridge.bind(tvm.runtime.convert(update), batch)
    for n in (1, 256, 512, 4096):
        calls.clear()
        runner.check(n)
        assert len(calls) == n
    batch.buffers[-1][-1].view[0] += 1
    with pytest.raises(ValueError, match="output"):
        batch.verify(4096)
    calls.clear()
    for bad in (0, -1, True, 1.0, 12, 4095, 8192, 2 ** 64 + 1):
        with pytest.raises(ValueError, match="length"):
            runner.check(bad)
    assert not calls


def test_native_defence_in_depth(bridge):
    x = np.arange(4, dtype="int32")
    case = Case((x,), (x,))
    calls = []
    runner = bridge.bind(
        tvm.runtime.convert(lambda a, b: calls.append(True)),
        native.Batch(case, 1, counts=rules.COUNTS),
    )
    result = (ct.c_int64 * 7)()
    for n, slots, distinct, nargs in [
        (2, 3, 1, 2),
        (1, 2, 0, 2),
        (0, 3, 0, 2),
        (3, 3, 0, 2),
        (8192, 3, 0, 2),
        (1, 3, 0, 4),
    ]:
        rc = bridge.lib.run_block_v2(
            _LIB.TVMFuncCall,
            _LIB.TVMSynchronize,
            runner.func.handle,
            runner.args,
            slots,
            nargs,
            distinct,
            n,
            0,
            0,
            p.CPU,
            result,
        )
        assert rc != 0 and not calls


def test_default_does_not_opt_in(bridge):
    x = np.arange(4, dtype="int32")
    case = Case((x,), (x,))
    with pytest.raises(ValueError, match="length"):
        native.Batch(case, 512, initial=x)
    with pytest.raises(ValueError, match="length"):
        native.Batch(case, 1).prepare(512)
    with pytest.raises(ValueError, match="counts"):
        bridge.bind(None, native.Batch(case, 1))
    with pytest.raises(ValueError, match="counts"):
        native.Batch(case, 1, counts=(1, 3, 5))
    with pytest.raises(ValueError, match="length"):
        native.Batch(case, 1, initial=x, counts=rules.COUNTS).prepare(2)
