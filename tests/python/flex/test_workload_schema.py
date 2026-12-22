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

"""The versioned workload report is immutable, deterministic and self-validating."""

from dataclasses import FrozenInstanceError, replace
import json
import pytest

from tvm.flex.workload import (
    Arithmetic,
    Edge,
    Input,
    Occurrence,
    Quantization,
    Report,
    Tensor,
    Workload,
)


def sample():
    tensor = Tensor((2, 4), "float32", ("N", "C"))
    workload = Workload(
        "add",
        (tensor, tensor),
        (tensor,),
        Arithmetic(8, 0, 8, 0, 0),
        attributes={"broadcast": [0, 1]},
    )
    call = Occurrence("call0", "add", workload.id, (Edge("arg0"), Edge("arg0")))
    return Report(
        inputs=(Input("arg0", "x", (tensor,)),),
        occurrences=(call,),
        workloads={workload.id: workload},
        outputs=(Edge("call0"),),
    )


def test_round_trip():
    report = sample()
    w = next(iter(report.workloads.values()))
    assert report.version == 1 and w.id.startswith("w-") and len(w.id) == 66
    assert Report.from_json(report.to_json()) == report
    assert report.to_json() == json.dumps(report.to_dict(), sort_keys=True, separators=(",", ":"))
    assert Report.from_json(json.dumps(report.to_dict(), indent=4)).to_json() == report.to_json()
    with pytest.raises(FrozenInstanceError):
        report.inputs = ()
    with pytest.raises(TypeError):
        report.workloads["extra"] = w
    with pytest.raises(TypeError):
        w.attributes["broadcast"][0] = 9
    copy = report.to_dict()
    copy["inputs"][0]["outputs"][0]["shape"][0] = 99
    assert report.inputs[0].outputs[0].shape == (2, 4)
    assert w.id != replace(w, attributes={"broadcast": [0, 2]}).id
    assert w.id == replace(w, attributes={"broadcast": (0, 1)}).id


@pytest.mark.parametrize(
    "path,value",
    [
        (("version",), 2),
        (("version",), True),
        (("inputs", 0, "id"), "call0"),
        (("inputs", 0, "outputs", 0, "shape", 0), -1),
        (("inputs", 0, "outputs", 0, "shape", 0), "anything"),
        (("inputs", 0, "outputs", 0, "dtype"), "guessed"),
        (("occurrences", 0, "workload_id"), "unknown"),
        (("occurrences", 0, "arguments", 0, "source"), "call0"),
        (("occurrences", 0, "arguments", 1, "port"), 3),
        (("outputs", 0, "source"), "dangling"),
        (("outputs", 0, "port"), -1),
        (("unknown_field",), 123),
    ],
)
def test_bad_description(path, value):
    raw = sample().to_dict()
    field = raw
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    with pytest.raises(ValueError, match=str(path[-1])):
        Report.from_json(json.dumps(raw))


def test_digest_and_duplicate_keys():
    raw = sample().to_dict()
    next(iter(raw["workloads"].values()))["op"] = "multiply"
    with pytest.raises(ValueError, match="workloads"):
        Report.from_json(json.dumps(raw))
    with pytest.raises(ValueError, match="duplicate"):
        Report.from_json('{"version":1,"version":2}')


def test_validate_quantization():
    with pytest.raises(ValueError, match="scale"):
        Quantization("input", 0, "int8", (-0.2,), (0,))
    with pytest.raises(ValueError, match="zero_point"):
        Quantization("weight", 1, "int8", (1.0,), (200,))
    with pytest.raises(ValueError, match="axis"):
        Quantization("weight", 1, "int8", (0.5, 0.2), (0,))
    with pytest.raises(ValueError, match="axis"):
        Tensor((1, 2), "int8", ("N", "N"))
