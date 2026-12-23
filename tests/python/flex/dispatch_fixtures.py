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

"""Small offline FLEX examples. Every latency is invented and expressed in microseconds."""

from dataclasses import replace
import numpy as np
import tvm
from tvm import relay
from tvm.driver import flex
from tvm.flex import dispatch as d

CPU = "llvm -device=flex_cpu -profile=host_scalar -intrinsics=portable_multi_dotp,portable_dotp"
EXACT = "int32-exact-v1"
PROOF = "fixture-v1: only shape and dtype affect legality, generated code and timing"


def dense_graph(handover=False, *, same_weight=False):
    """Build the three handover shapes, or A, B, dynamic C and a second use of A."""
    x = relay.var("x", shape=(3, 8), dtype="int8")
    w = ((np.arange(32) * 5 + 3) % 17 - 8).astype("int8").reshape(4, 8)
    a = relay.nn.dense(x, relay.const(w), out_dtype="int32")
    inputs = [x]
    if handover:
        b = relay.nn.dense(x, relay.const(w[:3]), out_dtype="int32")
        short = relay.strided_slice(x, [0, 0], [3, 7])
        c = relay.nn.dense(short, relay.const(w[:, :7].copy()), out_dtype="int32")
        outputs = (a, b, c)
    else:
        p = relay.var("weight", shape=(4, 8), dtype="int8")
        inputs.append(p)
        b = relay.nn.dense(x, relay.const(w if same_weight else w + 1), out_dtype="int32")
        c = relay.nn.dense(x, p, out_dtype="int32")
        outputs = (a, b, c, a)
    return tvm.IRModule.from_expr(relay.Function(inputs, relay.Tuple(outputs)))


def assessment(mod=None, target=CPU, runtime=None):
    if mod is None:
        mod = dense_graph()
    return flex.assess(flex.Model(mod, {}), target, runtime=runtime)


def snapshot(a, **kwargs):
    args = dict(
        compiler="tvm-fixture",
        toolchain="llvm-fixture",
        protocol="hot-2-v1",
        resources=d.Resources("test-provider", workers=1, scratch_bytes=1024),
    )
    return d.Snapshot.capture(a, **{**args, **kwargs})


def region(a, name, *calls, numerical=EXACT, **kwargs):
    return d.Region.bind(a, name, calls, numerical=numerical, **kwargs)


def task(a, name, *calls, **kwargs):
    args = dict(
        tir=name + "-primfunc",
        compute="dense",
        schedule="identity",
        abi="packed",
        space="fixed",
        equality="structural",
        numerical=EXACT,
    )
    return d.Task.bind(a, name, calls, **{**args, **kwargs})


def candidate(r, t, label=None, **kwargs):
    return d.Variant(
        id=label or f"{r.id}.{t.id}",
        region=r.id,
        interface=r.interface,
        steps=(d.Step(t.id, r.calls),),
        **kwargs,
    )


def trial(study, t, value, **kwargs):
    args = dict(
        id="trial." + t.id,
        task=t.id,
        task_digest=t.digest,
        snapshot=study.snapshot,
        context="ctx." + t.id,
        trace=("EnterPostproc",),
        placement=t.execution,
        correct=True,
        replayed=True,
        launch_ok=True,
        unit="us",
        samples=(value, value),
    )
    return d.Trial(**{**args, **kwargs})


def dense_case(*, same_weight=False):
    a = assessment(dense_graph(same_weight=same_weight))
    regions = tuple(
        region(a, name, f"call{i}", fallback=name + ".default") for i, name in enumerate("ABC")
    )
    tasks, variants, costs = [], [], {}
    for suffix, call, group in (("", "call0", regions[:2]), (".dynamic", "call2", regions[2:])):
        for control, us in (("default", 7), ("trivial", 9)):
            t = task(a, control + suffix, call, schedule=control, reuse_proof=PROOF)
            tasks.append(t)
            costs[t.id] = us
            for r in group:
                variants.append(candidate(r, t, r.id + "." + control, control=control))
    packed = task(
        a,
        "packed",
        "call0",
        kernel_id="i8_multi4",
        packing="blocked-N4",
        reuse_proof=PROOF,
        schedule="tiled",
        space="tiles",
        use_meta_schedule=True,
    )
    tasks.append(packed)
    costs[packed.id] = 3
    variants.extend(candidate(r, packed, priority=10) for r in regions)
    study = d.Study(snapshot(a), regions, tuple(tasks), tuple(variants))
    return a, study, tuple(trial(study, t, costs[t.id]) for t in tasks)


def changed(items, key, **kwargs):
    assert sum(x.id == key for x in items) == 1
    return tuple(replace(x, **kwargs) if x.id == key else x for x in items)


def find(items, key):
    return next(x for x in items if x.id == key)


FLOAT = "fp32-rtol-1e-5-atol-1e-6"
FORMATS = {"X": ("NCHW", "OIHW"), "Y": ("NHWC", "HWIO")}


def conv_graph(equal=False, branch=False, change=0):
    """Two 1x1 calls with explicit weights. Optionally add a second consumer of A."""
    x = relay.var("data", shape=(1, 4, 2, 3))

    def conv(data, channels, offset):
        w = (
            ((np.arange(4 * channels) + offset) % 5 - 2)
            .astype("float32")
            .reshape(channels, 4, 1, 1)
        )
        return relay.nn.conv2d(
            data,
            relay.const(w),
            channels=channels,
            kernel_size=(1, 1),
            data_layout="NCHW",
            kernel_layout="OIHW",
        )

    first = conv(x, 4, change)
    second = conv(first, 4 if equal else 8, 2)
    return tvm.IRModule.from_expr(relay.Tuple([second, conv(first, 8, 3)]) if branch else second)


def layout_case(price=2, *, equal=False, branch=False):
    a = assessment(conv_graph(equal=equal, branch=branch))
    ids = tuple(c.id for c in a.report.occurrences)
    r = region(a, "chain", *ids, numerical=FLOAT)
    costs = {"AX": 5, "AY": 2, "BX": 4, "BY": 5, "CY": 3, "X": 5, "Y": 2}
    tasks = {}
    variants = []
    for label in ("XYY",) if branch else ("XY", "YX") if equal else ("XX", "YX", "XY", "YY"):
        steps = []
        for i, layout in enumerate(label):
            name = layout if equal else "ABC"[i] + layout
            work = a.report.workloads[a.report.occurrences[i].workload_id]
            data, kernel = FORMATS[layout]
            t = task(
                a,
                name,
                ids[i],
                compute="conv2d",
                numerical=FLOAT,
                layout=d.conv_layout(work, data, kernel),
                packing="transpose" if layout == "Y" else None,
                reuse_proof=PROOF if equal else None,
            )
            assert tasks.setdefault(name, t) == t
            steps.append(d.Step(name, (ids[i],)))
        v = d.Variant(label, r.id, r.interface, tuple(steps))
        edges = d.conversions(a, r, v, tuple(tasks.values()))
        charges = tuple(d.Charge(edge.id, "conversion", price) for edge in edges)
        variants.append(replace(v, charges=charges))
    study = d.Study(snapshot(a), (r,), tuple(tasks.values()), variants)
    records = tuple(trial(study, t, costs[name]) for name, t in tasks.items())
    return a, study, records
