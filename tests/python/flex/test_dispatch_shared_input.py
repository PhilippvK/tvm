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

"""An external tensor may feed both raw integer and QNN consumers."""

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc

from compiler_fixtures import extract
from qnn_fixtures import execute, host


def pair(reverse=False, conflict=False):
    data = relay.var("x", shape=(1, 4, 4, 4), dtype="int8")
    c = relay.const
    kernel = c(np.arange(16, dtype="int8").reshape(4, 4, 1, 1))
    options = dict(kernel_size=(1, 1), channels=4, out_dtype="int32")
    q = relay.qnn.op.conv2d(
        data, kernel, c(-3), c(0), c(0.5), c(0.125), data_layout="NHWC", **options
    )
    raw = (
        relay.nn.conv2d(data, kernel, data_layout="NCHW", **options)
        if conflict
        else relay.cast(data, "int32")
    )
    mod = tvm.IRModule.from_expr(relay.Tuple([q, raw] if reverse else [raw, q]))
    pos = "call0" if reverse else "call1"
    return extract(mod, target=host(), per_call={pos: [fc.Implementation(qnn="direct")]})


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_storage_preserves_both_consumers(reverse):
    ex = pair(reverse)
    (region,) = ex.study.regions
    (port,) = [p for p in region.interface.inputs if p.edge.source == "arg0"]
    assert port.tensor.dtype == port.tensor.logical_dtype == "int8"
    assert port.tensor.axes == tuple("NHWC")
    report = ex.assessment.report
    views = {
        call.operator: report.workloads[call.workload_id].inputs[0].logical_dtype
        for call in report.occurrences
    }
    assert views == {"cast": "int8", "qnn.conv2d": "real"}
    x = np.arange(64, dtype="int8").reshape(1, 4, 4, 4)
    widened = x.astype("int32")
    quant = (widened + 3) @ np.arange(16, dtype="int32").reshape(4, 4).T
    outputs = execute(fc.build_default(ex), x=x)
    np.testing.assert_array_equal(outputs[int(reverse)], widened)
    np.testing.assert_array_equal(outputs[int(not reverse)], quant)


def test_same_shape_does_not_make_two_declared_axes_compatible():
    with pytest.raises(ValueError, match="inconsistent input views"):
        pair(conflict=True)
