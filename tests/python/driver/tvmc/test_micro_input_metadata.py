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
"""Test input discovery on the microTVM runner without a board."""

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import tvm
from tvm.driver import tvmc
from tvm.driver.tvmc import runner


@pytest.mark.skipif(not runner.SUPPORT_MICRO, reason="microTVM unavailable")
@pytest.mark.parametrize("kind", ["graph", "aot"])
def test_micro_input_metadata(kind, tmp_path, monkeypatch):
    """Use the executor's real input names, ranks and dtypes even over AOT RPC."""
    package = Mock(spec=tvmc.TVMCPackage, type="mlf", project_dir=str(tmp_path), executor_type=kind)
    package.params = {}
    package.graph = "mock"
    monkeypatch.setattr(runner.project.GeneratedProject, "from_directory", Mock())
    session = MagicMock()
    monkeypatch.setattr(tvm.micro, "Session", Mock(return_value=session))
    executor = Mock()
    executor.get_input_info.return_value = (
        {"image": (1, 2, 3), "scale": (2,)},
        {"image": "int8", "scale": "float32"},
    )
    executor.get_num_outputs.return_value = 1
    executor.get_output.return_value.numpy.return_value = np.array([3], dtype="int32")
    monkeypatch.setattr(tvm.micro, f"create_local_{kind}_executor", Mock(return_value=executor))
    result = runner.run_module(package, device="micro", fill_mode="ones")
    executor.get_input_info.assert_called_once_with()
    inputs = executor.set_input.call_args.kwargs
    assert set(inputs) == {"image", "scale"}
    assert inputs["image"].dtype == np.int8 and inputs["image"].shape == (1, 2, 3)
    assert inputs["scale"].dtype == np.float32 and inputs["scale"].shape == (2,)
    assert executor.load_params.call_count == int(kind == "graph")
    np.testing.assert_array_equal(result.outputs["output_0"], [3])
