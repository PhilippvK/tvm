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

"""Direct spatial layout handling, including both depthwise encodings."""
from dataclasses import replace

import numpy as np
import pytest
from tvm import meta_schedule as ms
from tvm.flex import dispatch as d

from compiler_fixtures import fc, get_task, native
from dispatch_fixtures import assessment
from spatial_fixtures import HOST, run, sample, single


def physical(mod, data, kernel, out=None):
    info = assessment(mod, target=HOST)
    work = info.report.workloads[info.report.occurrences[0].workload_id]
    return d.conv_layout(work, data, kernel, out)


@pytest.mark.parametrize(
    "opts,formats",
    [
        ({}, ("NHWC", "HWOI")),
        ({"dtype": "float32"}, ("NCHW", "OHWI", "NHWC")),
        ({"groups": 2, "point": True}, ("NHWC", "OHWI", "NCHW")),
        ({"groups": 2}, ("NHWC", "HWIO")),
        ({"groups": 4}, ("NHWC", "HWOI")),
        ({"groups": 4, "split": True}, ("NHWC", "HWIO")),
        ({"dynamic": True}, ("NHWC", "OIHW")),
        ({"zero": -13}, ("NHWC", "HWOI")),
        ({"zero": -13}, ("NCHW", "HWOI", "NHWC")),
        ({"zero": -13}, ("NHWC", "HWOI", "NCHW")),
    ],
)
def test_direct_layouts(opts, formats):
    mod, feed, ref = sample(**opts)
    layout = physical(mod, *formats)
    ex = single(mod, fc.Implementation(layout=layout))
    task = get_task(ex, "op.spatial")
    db = ms.database.MemoryDatabase()
    plan = fc.select(ex, [native(db, ex, task, 1)], database=db)
    assert plan.assignments["call0"].task == task.id
    assert (task.packing == "transpose") == ("dynamic" not in opts)
    replay = fc.Selection.from_json(plan.to_json())
    factory = fc.build(ex, replay, database=db)
    np.testing.assert_array_equal(run(factory, feed), ref)


def test_bad_axes_and_runtime_filter():
    mod, _, _ = sample(dynamic=True)
    layout = physical(mod, "NHWC", "OHWI")
    with pytest.raises(ValueError, match="constant weight"):
        single(mod, fc.Implementation(layout=layout))
    with pytest.raises(ValueError, match="qnn_axis"):
        single(mod, fc.Implementation(layout=replace(layout, axes={"weight": (0,)})))
