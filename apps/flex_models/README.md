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
