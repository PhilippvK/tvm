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

"""Small independent correctness vectors and simulated observations."""

import numpy as np

from tvm.flex.dispatch import validation as v, space
from tvm.flex.intrin.packing import pack_weight
from compiler_fixtures import extract, one_dense, get_task
from dispatch_fixtures import conv_graph, FLOAT
from test_dispatch_pointwise import choices, conv
from planning_fixtures import SCALAR, three

SERIAL = space.Config(rules=("serial",), orders=("mn",))


def dense_data(base, *, multiple=False, offset=0):
    x = np.arange(24, dtype="int8").reshape(3, 8) - 13 + offset
    w = np.arange(32, dtype="int8").reshape(4, 8)
    weights = (w, w + 1, w - 18) if multiple else (w,)
    outputs = [x.astype("int32") @ a.astype("int32").T for a in weights]
    args = {"x": x}
    if multiple:
        args["w"] = weights[2]
        outputs.append(outputs[0])
    cases = {}
    for link in base.links:
        if link.task not in base.search_tasks:
            continue
        task = next(t for t in base.study.tasks if t.id == link.task)
        i = int(link.calls[0][4:])
        weight = weights[i]
        if task.packing:
            entry = base.assessment.resolution.profile.catalog.get(task.kernel.id)
            weight = pack_weight(weight, entry)
        cases[task.id] = v.Case((x, weight), (outputs[i],))
    return args, tuple(outputs), cases


def study(
    *,
    target=SCALAR,
    budget=2,
    multiple=False,
    offset=0,
    protocol=None,
    seed=5,
    config=SERIAL,
    **kwargs,
):
    base = extract(three() if multiple else one_dense(), target=target, **kwargs)
    args, outputs, cases = dense_data(base, multiple=multiple, offset=offset)
    return v.create(
        base,
        inputs=args,
        outputs=outputs,
        cases=cases,
        protocol=protocol or v.Protocol(),
        budget=budget,
        seed=seed,
        config=config,
    )


def samples(cost=4):
    return v.Simulation((cost * 1e-6,) * 2, compile_us=2, run_us=3, wall_us=6)


def pointwise(target, *, protocol=v.Protocol(), **kwargs):
    mod = conv_graph()
    groups = choices(mod, ("XX", "YX"), kernels={("YX", 0): "f32_dot4"})
    base = extract(mod, target=target, **kwargs, groups=groups, conversion_us=0.5, numerical=FLOAT)
    x = np.arange(24, dtype="float32").reshape(1, 4, 2, 3) - 7
    a = conv(x, 4, 0)
    y = conv(a, 8, 2)
    w0 = (np.arange(16) % 5 - 2).astype("float32").reshape(4, 4, 1, 1)
    w1 = ((np.arange(32) + 2) % 5 - 2).astype("float32").reshape(8, 4, 1, 1)
    cases = {
        get_task(base, "chain.XX", 0).id: v.Case((x, w0), (a,)),
        get_task(base, "chain.XX", 1).id: v.Case((a, w1), (y,)),
        get_task(base, "chain.YX", 0).id: v.Case(
            (x.transpose(0, 2, 3, 1), w0.reshape(4, 1, 1, 4)), (a.transpose(0, 2, 3, 1),)
        ),
    }
    return v.create(
        base,
        protocol=protocol,
        inputs={"data": x},
        outputs=(y,),
        cases=cases,
        config=SERIAL,
        budget=3,
    )
