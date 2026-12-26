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

"""Physical activation layouts across scalar, per-channel and broadcast operations."""

import numpy as np
import pytest
import tvm
from tvm import relay
from tvm import meta_schedule as ms
from tvm.flex import dispatch as d

from compiler_fixtures import fc, get_task, native
from dispatch_fixtures import find
from qnn_fixtures import chain, execute, host, layouts


def views(ex):
    v = find(ex.study.variants, "graph.option1")
    group = find(ex.study.regions, v.region)
    return tuple(e.id for e in d.conversions(ex.assessment, group, v, ex.study.tasks))


def selected(ex, prices=None):
    """Offer only the requested column so unpriced views are errors."""
    db = ms.database.MemoryDatabase()
    steps = find(ex.study.variants, "graph.option1").steps
    tasks = {s.task for s in steps}
    records = [native(db, ex, task, 1) for task in ex.study.tasks if task.id in tasks]
    picked = fc.select_graph(ex, records, database=db, conversion_us=prices or {})
    assert picked.total_us == len(steps) + sum((prices or {}).values())
    assert dict(picked.charges) == (prices or {})
    saved = fc.GraphSelection.from_json(picked.to_json())
    return fc.build(ex, saved, database=db)


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("source,dest,negative", [("NHWC", "NCHW", False), ("NCHW", "NHWC", True)])
def test_quantized_chain(kind, source, dest, negative):
    mod, x, (expected,) = chain(source, negative=negative)
    ex = layouts(mod, host(kind), {0: (source, "OHWI", dest), 3: (dest, "OIHW", source)})
    assert views(ex) == ()
    for i in [1, 2]:
        assert get_task(ex, "graph.base", i).activation is None
        a = get_task(ex, "graph.option1", i).activation
        assert (a.source, a.data, a.index) == (source, dest, 0)
    physical = (1, 6, 5, 7) if dest == "NCHW" else (1, 5, 7, 6)
    for i in range(4):
        task = get_task(ex, "graph.option1", i)
        fn = ex.tasks[task.id].dispatched[0]["main"]
        io = [fn.buffer_map[p] for p in (fn.params[0], fn.params[-1])]
        if i > 0:
            assert tuple(io[0].shape) == physical
        if i < 3:
            assert tuple(io[1].shape) == physical
    assert expected.size == 210
    for factory in (fc.build_default(ex), selected(ex)):
        assert len(factory.flex_manifest.invocations) == 4
        (actual,) = execute(factory, x=x)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


def test_clip_external_boundary():
    mod, x, refs = chain(clip=True, expose=True)
    ex = layouts(mod, host(), {0: ("NHWC", "OHWI", "NCHW"), 4: ("NCHW", "HWIO", "NHWC")})
    edge = "call3.0:NCHW->NHWC"
    assert views(ex) == (edge,)
    factory = selected(ex, {edge: 2})
    assert sum(i.call is None for i in factory.flex_manifest.invocations) == 1
    for actual, expected in zip(execute(factory, x=x), refs):
        np.testing.assert_array_equal(actual, expected)


def test_explicit_copies_when_original_intermediates_win():
    mod, x, refs = chain()
    ex = layouts(mod, host(), {0: ("NHWC", "OHWI", "NCHW"), 3: ("NCHW", "OIHW", "NHWC")})
    db = ms.database.MemoryDatabase()
    prices = {"call0.0:NCHW->NHWC": 3, "call2.0:NHWC->NCHW": 4}
    records = [
        native(db, ex, get_task(ex, "graph." + variant, i), 1)
        for i, variant in enumerate(("option1", "base", "base", "option1"))
    ]
    picked = fc.select_graph(ex, records, database=db, conversion_us=prices)
    assert picked.charges == prices and picked.total_us == 11
    factory = fc.build(ex, picked, database=db)
    assert sum(i.call is None for i in factory.flex_manifest.invocations) == 2
    np.testing.assert_array_equal(execute(factory, x=x)[0], refs[0])


def fp_conv(x, weight, groups=1):
    return relay.nn.conv2d(
        x,
        relay.const(weight),
        channels=weight.shape[0],
        kernel_size=weight.shape[-2:],
        groups=groups,
    )


@pytest.mark.parametrize("channels,groups,reverse", [(3, 3, False), (6, 3, True)])
def test_fp32_grouped_and_depthwise_to_pointwise(channels, groups, reverse):
    # Flat OC encodes multiplier 3 in the depthwise case. Nine channels exercise odd tails.
    x = np.arange(channels * 4 * 5, dtype="float32").reshape(1, channels, 4, 5) % 11 - 6
    w = (
        np.arange(9 * channels // groups * 4, dtype="float32").reshape(9, channels // groups, 2, 2)
        % 5
        - 2
    )
    depth = fp_conv(relay.var("x", shape=x.shape, dtype="float32"), w, groups=groups)
    b = np.arange(9, dtype="float32").reshape(9, 1, 1) - 3
    biased = relay.const(b) + depth if reverse else depth + relay.const(b)
    weight = (np.arange(5 * 9, dtype="float32").reshape(5, 9, 1, 1) % 7) - 1
    out = fp_conv(relay.clip(biased, -5, 18), weight)
    mod = tvm.IRModule.from_expr(out)
    ex = layouts(mod, host(), {0: ("NCHW", "IOHW", "NHWC"), 3: ("NHWC", "HWIO", "NCHW")})
    assert views(ex) == ()
    assert get_task(ex, "graph.option1", 1).activation.index == int(reverse)
    patches = np.lib.stride_tricks.sliding_window_view(x, (2, 2), axis=(2, 3))
    parts = [
        np.einsum("ncyxij,ocij->noyx", p, k)
        for p, k in zip(np.split(patches, groups, axis=1), np.split(w, groups))
    ]
    ref = np.einsum(
        "ncyx,oc->noyx", np.clip(np.concatenate(parts, axis=1) + b, -5, 18), weight[:, :, 0, 0]
    )
    np.testing.assert_array_equal(execute(selected(ex), x=x)[0], ref)


def test_branch_reuses_copy_until_residual():
    data = np.arange(60, dtype="float32").reshape(1, 3, 4, 5)
    x = relay.var("x", shape=data.shape, dtype="float32")
    w = np.eye(3, dtype="float32").reshape(3, 3, 1, 1)
    first = relay.nn.bias_add(fp_conv(x, w), relay.const(np.ones(3, dtype="float32")), axis=-3)
    left = fp_conv(first, 2 * w)
    right = fp_conv(first, 3 * w)
    # Right and the join both need the original view. Left reads the mixed producer directly.
    mod = tvm.IRModule.from_expr((left + first) + right)
    ex = layouts(mod, host(), {0: ("NCHW", "OHWI", "NHWC"), 2: ("NHWC", "HWOI", "NCHW")})
    edge = "call1.0:NHWC->NCHW"
    assert views(ex) == (edge,)
    factory = selected(ex, {edge: 4})
    np.testing.assert_array_equal(execute(factory, x=data)[0], 6 * (data + 1))
    assert sum(i.call is None for i in factory.flex_manifest.invocations) == 1


@pytest.mark.parametrize("bias", [True, False])
def test_equal_extents_are_not_channel_evidence(bias):
    x = relay.var("x", shape=(1, 3, 3, 3), dtype="float32")
    w = np.eye(3, dtype="float32").reshape(3, 3, 1, 1)
    y = fp_conv(x, w)
    b = relay.const(np.arange(3, dtype="float32"))
    spatial = relay.nn.bias_add(y, b, axis=2) if bias else y + b
    mod = tvm.IRModule.from_expr(spatial)
    ex = layouts(mod, host(), {0: ("NCHW", "OHWI", "NHWC")})
    assert views(ex) == ("call0.0:NHWC->NCHW",)
    assert get_task(ex, "graph.option1", 1).activation is None
    with pytest.raises(ValueError, match="activation layout"):
        fc.extract(
            mod,
            host(),
            numerical="exact",
            toolchain="host",
            protocol="check",
            per_call={"call1": [fc.Implementation(activation=d.ActivationLayout("NCHW", "NHWC"))]},
        )
