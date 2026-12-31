<!--
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
-->

# External FLEX leaf library

These are application assets. Installing TVM, importing `tvm` and selecting a
target do not import this package. The application adds this checkout's
`apps` directory to its Python path and explicitly installs the generators
it trusts. TVM validates the data-only catalog against those bindings.

## Using the example

```python
from pathlib import Path
from flex_models import pie
from tvm.flex.dispatch import compiler as fc

# Install known generators and write data for this experiment.
profile = pie.templates(workers=2)
path = Path("device.json").resolve()
path.write_text(profile.to_json())
target = f"c -device=flex_cpu -profile={path} -intrinsics=pie -num-cores=2"
policy = fc.CRTPolicy(launches=(0, 2), position_factors=(1, 2, 8))
design = fc.crt_design(report, target, scratch_bytes=20480, policy=policy)
```

`report` is the result of `tvm.driver.flex.describe` for the whole graph.
Use `design.target` or persist `design.profile` for extraction. It contains
the concrete K specializations required by that graph. Use
`design.resources` and select proposals from `design.per_call`. Inspect
`design.points` for excluded alternatives. Demanding a fused QNN region
requires an exclusive bias and requantization chain. Set `fused=False`
for isolated contractions. The policy defaults to software loops. Running
the optional hardware variants also requires a verified runtime, context
switch handling and checks on the linked instructions.

In a fresh process, call the same library factory before consuming the
profile or replaying a record. A catalog names content identities and
contains no paths to executable plugins. Registration binds a contract
and source bundle via `tvm.flex.intrin.library.bind`. The library author
supplies all defining sources, generator dependencies and configuration,
including a reference implementation where needed. This is an explicit
trust boundary. A hash checks identity, not correctness or provenance.

## What the library supplies

* The device profile and availability of extensions, instructions, worker
  sets and supported loop parameters.
* Signed INT8 dot updates and broadcast reductions. A KN tile packs an
  output-channel group into contiguous lanes. KM makes positions contiguous.
  The reduction covers logical K for broadcast tiles. A dot may cover a
  fixed block or a complete physical span with zero-padded weights.
* C leaf bodies for the declared ABI, target-specific constraints, and
  optional gather and terminal operations. The gather contract includes
  its destination pitch. The terminal stage requires exact signed Q31
  double rounding. `TVM_FLEX_REFERENCE_IMPL` selects host reference bodies.
* No model, call index, schedule, search callback or winner selection.

The application owns the target-specific code and its tests. The compiler
handles matching, specialization, padding, private storage accounting,
loop construction, numerical checks and replay. Changing these examples
changes artifact identities. Rebuild records against a new catalog and
retain historical measurements with their original compiler revision.

## Native CPU examples

The K1 example uses exactly the same `llvm -device=flex_cpu` interface as
other LLVM deployments. It supplies both fixed updates and register
panels. A bare board profile describes hardware. The separate version-two
catalog describes the available kernels. Applications using the former
`tvm.flex.intrin.x60` and `tvm.flex.intrin.ime1` modules should import them
from `flex_models` and regenerate their records with the new catalog.

The following code uses the physical groups of one verified Muse Pi Pro.
Recheck them on every device. The native runtime must implement
`runtime.BindCPUGroup` and `runtime.ResetCPUAffinity`.

```python
from pathlib import Path
import numpy as np
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc, Resources
from flex_models import k1, x60

# The library author or deployment tool prepares the catalog once.
profile = x60.profile("muse_pi_pro", [
    x60.kernel(x60.Panel("ime1", 8, 16, 2), row_group=2),
    x60.kernel(x60.Panel("rvv", 4, 32, 4), row_group=2),
])
path = Path("native.json").resolve()
path.write_text(profile.to_json())

# The worker starts here with the saved JSON and trusted applications on its path.
k1.install(path)
target = (
    f"llvm -device=flex_cpu -profile={path} -intrinsics=ime1,rvv"
    " -mabi=lp64d -num-cores=8 -opt-level=3"
    " -mattr=+m,+a,+f,+d,+c,+v,+zvl256b -flex-rvv-vlen=256"
)
cpus = tuple(range(8))
roles = {"all": cpus, "ime": cpus[:4]}
hardware = fc.CPUDeployment(
    {"rvv": cpus, "ime1": cpus[:4]}, 32, cpu_vector_bytes=dict.fromkeys(cpus, 32)
)
x = relay.var("data", shape=(128, 128), dtype="int8")
w = relay.const(np.arange(128 * 128).astype("int8").reshape(128, 128))
mod = tvm.IRModule.from_expr(relay.nn.dense(x, w, out_dtype="int32"))
ex = fc.extract(
    mod, target, deployment=hardware, resources=Resources("native", 8, 1 << 20, roles, True),
    numerical="signed-exact", protocol="example", toolchain="llvm22", tune_panels=True,
)
(task,) = ex.search_tasks
ctx = fc.panel_context(ex, task, [fc.PanelSchedule(rows=2, columns=2)], seed=37)
(schedule,) = ctx.generate_design_space()
factory = fc.build_panel_candidate(ex, task, schedule)
```

This constructs one legal candidate. Timing and measured record selection
are separate steps. Save the graph, parameter dictionary, compiled TVM
object and **every named object in `factory.flex_objects`**. Link the
objects for the target ABI. Restore the worker pool even after a failed
invocation. The host must never execute a cross-compiled object.

* Use `updates.profile()` for the older RVV multi-dot and IME1 update
  adapters. Supply the verified IME1 payload in
  `CPUDeployment.objects["ime1"]` when requesting that update.
* For an imported register panel use `x60.ImportedPanel` with its exact
  object digest. The application supplies the payload in the indicated
  object slot. Generator and object validation are independent of public
  entry aliases. `k1.install` verifies this example library only.
* A fresh worker needs the matching source library. It can start from
  `k1.install(path)` without reconstructing the tile parameters. Profile
  parsing never loads plugins. Unbound entries remain ineligible.
  `-intrinsics` filters families. An embedded profile selects the board
  and the available implementations, while deployment evidence attests
  actual CPU IDs, features and vector lengths.

### External panel contract

The native ABI takes A, packed B, writable C, the complete reduction K
and the C row stride in elements. The reference lowering supports signed
INT8 operands and INT32 accumulation. The kernel initializes an entire
M×N output block. The descriptor's operation is the **register block**
and K step. `Native.tile` is the smallest indivisible compute tile. Their
componentwise quotient gives register blocking and the number of inner
K steps. K must divide into complete steps times unroll. Offline B is
`[N/n, K/k, n, k]`. An optional three-argument pack function maps
`(A, private_buffer, K)` without changing the panel size. The application
guarantees the pack/kernel pair, object format, instructions and symbols.
A separate update ABI accumulates into C and may accept A and C strides.

Provide `Machine`, `Requirements`, `Native`, the operation, layout,
calling convention and `Codegen`. Bind the resulting entry with
`library.bind` and a trusted `NativeCode`. A generated object supplies
both assembly and verification callbacks. A precompiled object supplies
a verifier and a fixed digest. An update supplies the C adapter and any
preamble. Define the instruction source outside the compiler. No compiler
edit is needed for another block, worker mask or implementation within
these contracts. A new physical layout or calling convention may need a
new lowering rule.

See `tests/python/flex/test_native_{leaf,profile}.py` for renamed choices,
custom extensions, disjoint capabilities, a 6×10×4 example, and
fresh-process and tamper checks. All K1 implementations in this example
use the shared CPU dispatch key.

## Replaying a convolution through MetaSchedule

This standalone host example builds one padded INT8 convolution. It
requires the LLVM build and external toolchain described above. Put
`apps` on `PYTHONPATH`. Both available panel implementations see the
same arithmetic, packed operands, output ABI and eight-worker mask.
Changing the leaf unroll factor creates a distinct choice in one union.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import tvm
from tvm import relay
from tvm.flex.dispatch import compiler as fc, Resources
from flex_models import k1, x60

x = relay.var("data", shape=(1, 8, 8, 16), dtype="int8")
w = np.arange(3 * 3 * 16 * 32).astype("int8").reshape(3, 3, 16, 32)
y = relay.qnn.op.conv2d(
    x, relay.const(w), relay.const(-7, "int32"), relay.const(0, "int32"),
    relay.const(0.1, "float32"), relay.const(0.5, "float32"),
    channels=32, kernel_size=(3, 3), padding=(1, 1),
    data_layout="NHWC", kernel_layout="HWIO", out_dtype="int32",
)
cpus = tuple(range(8))
kernels = [x60.kernel(x60.Panel("rvv", 4, 16, u)) for u in (1, 2)]
profile = x60.profile("muse_pi_pro", kernels)
with TemporaryDirectory() as folder:
    path = Path(folder, "profile.json")
    path.write_text(profile.to_json())
    k1.install(path)
    name = str(path).replace("\\", "\\\\").replace("'", "\\'")
    target = (
        f"llvm -device=flex_cpu -profile='{name}' -intrinsics=rvv -mabi=lp64d"
        " -num-cores=8 -opt-level=3 -mattr=+m,+a,+f,+d,+c,+v,+zvl256b -flex-rvv-vlen=256"
    )
    ex = fc.extract(
        tvm.IRModule.from_expr(y), target, affinity_timing="inclusive",
        resources=Resources("native", 8, 20480, {"all": cpus}, True),
        deployment=fc.CPUDeployment(
            {"rvv": cpus}, 32, cpu_vector_bytes=dict.fromkeys(cpus, 32)
        ),
        per_call={"call0": [
            fc.Implementation(patch=fc.PatchPanel(k.id), cpu_ids=cpus)
            for k in kernels
        ]},
        numerical="signed-exact", protocol="compile-only", toolchain="llvm22",
    )

(space,) = fc.convolution_spaces(ex, "call0", seed=37)
points = space.candidates()
assert len({p.task for p in points}) == 2
point = points[0]  # Illustrate one trace without ranking it.
op = space.lower(point)
mapping = {"call0": point.task}
scheduled = fc.build_convolution_candidate(ex, mapping, schedules={"call0": point})
fixed = fc.build_spatial_candidate(ex, mapping)
```

The example cross-compiles both deployments. It never executes them.
Keep the named entries of `scheduled.flex_objects` and pair the selected
graph with its own parameters. The fixed version preserves the selected
implementation and worker policy. A graph assembled with its original
default tasks is a separate baseline.

* `fc.convolution_spaces` returns one `TuneContext` wrapper per compatible
  physical workload. Supply a factory such as
  `search_strategy=lambda: tvm.meta_schedule.search_strategy.EvolutionarySearch()`
  to create an independent strategy in each context. Use the existing
  MetaSchedule lifecycle on `space.context`. Validate each returned
  schedule with `space.resolve(candidate.sch)`.
* `space.candidates()` returns a seeded example from each generated
  sketch. The tuning program covers one position group. Use
  `space.lower(point)` for the whole operator with real patch accesses,
  worker launch, corrections and stores. Use the graph to account for
  any external layout conversions and affinity transitions.
* On native CPUs, materialized local patches share the fixed spatial
  emitter. HWI visits channels inside each spatial tap. IHW visits taps
  inside each channel. Image padding uses the signed activation zero point,
  and alignment lanes use zero. A provider may pack the resulting patch
  before the product. A local full-K product declares the strided output
  span as `(tile_rows - 1) * ldc + tile_columns` elements.
* A trace describes the arithmetic tile. Its measurement also includes
  the lowering around that tile. Rebuild the spaces when changing compiler
  revisions. Local gather and panel ABI changes version the affected native
  workloads. Materialized fixed updates carry the gather version in their
  task identity. A prior decision may still be legal, but it needs a fresh
  measurement before ranking. Keep independently built fixed controls
  separate from native schedule records.
* After checking the output, use `space.commit(db, point, seconds)` with
  positive trial times and one record per trace. In a new process install
  the same trusted catalog and reconstruct **all** spaces represented in
  a JSON database before opening it. The JSON reader resolves TensorIntrin
  names eagerly. `space.ranked(db)` returns median seconds and the verified
  schedule for each trace. `space.best(db)` ranks within one physical
  workload only. Use separate confirmation measurements across shortlisted
  alternatives, including fixed controls, before assigning a graph.
* Keep the default mapping for unselected calls. Map every covered call in
  a fused region to the chosen task ID and pass the lead occurrence's
  point in `schedules`. Use `fc.build_crt_candidate` as the matched fixed
  control for a CRT graph. Current admission covers signed ordinary and
  pointwise convolutions. Depthwise needs a different reduction contract.

See `tests/python/flex/test_convolution_space.py` for CRT and Linux,
multiple matching implementations, independent stages, reversed order
and reloading native records. `test_convolution_update.py` checks
partial reduction tiles alongside full-K panels. The two
`test_convolution_gather*.py` files check patch contents, strided output
bounds, correction vectors and stale database rejection.

## Discovering a bias and requantization epilogue

For a placed CPU graph, `patch_epilogues=True` asks the extractor to
consider each local full-reduction panel at its use site. It retains
the original choices. A legal sibling replaces three consecutive source
operations with one executor call. The same workers gather and multiply,
add the activation correction and bias, and rescale and store signed INT8.
The compiler reuses the canonicalized Relay fixed-point expression.

To try this with the preceding host example, insert the following lines
immediately before `with TemporaryDirectory() as folder:`.

```python
biased = relay.nn.bias_add(y, relay.const(np.arange(32, dtype="int32")), axis=3)
y = relay.qnn.op.requantize(
    biased, relay.const(np.full(32, 0.05, dtype="float32")), relay.const(0),
    relay.const(0.25), relay.const(-3), axis=3, out_dtype="int8",
)
```

Pass `patch_epilogues=True` and
`pass_config={"tir.tflite_double_rounding": True}` to `fc.extract`.
Replace the code starting at `(space,) =` with the following.

```python
for offer in ex.patch_epilogues:
    print(offer.call, offer.implementation.patch.kernel, offer.task or offer.reason)

offer = next(item for item in ex.patch_epilogues if item.task)
(space,) = fc.convolution_spaces(ex, offer.call, task_ids=[offer.task], seed=37)
point = space.candidates()[0]
mapping = dict.fromkeys(offer.covered, offer.task)
fixed = fc.build_spatial_candidate(ex, mapping)
scheduled = fc.build_convolution_candidate(ex, mapping, schedules={offer.call: point})
(invocation,) = scheduled.flex_manifest.invocations
assert invocation.covered == ("call0", "call1", "call2")
assert invocation.candidate == point.key
```

This example has only three source calls. For a larger model, keep the
other assignments and use `mapping.update(dict.fromkeys(offer.covered, offer.task))`.
Choose at most one implementation per source call. Each fused option gets
its own task and native workload identity, including the tail operands.
The trace still schedules the INT32 arithmetic tile. Deploy through
`space.lower(point)` or the graph builder to include the final store.
Never assign the unfused trace, times or record to the fused task.

The implementation requires an ordinary signed INT8 NHWC convolution
with INT32 accumulation, constant per-channel INT32 bias, constant
per-axis requantization to INT8, and TFLite double rounding. Each internal
result has one consumer. The final INT8 result can have multiple consumers.
The tile adds `4 * tile_rows * output_channels` bytes per worker. The team
must fit the resource limit, including its original allocations. Partial
updates, global gathers and NCHW inputs currently keep their original
paths. An explicit `fc.Implementation(patch=..., fuse="bias_requantize")`
requires a valid chain and raises a diagnostic when it cannot be lowered.
The older single-call `fc.build_default(ex, patch_epilogue=...)` API
remains available for its fixed graphs.
