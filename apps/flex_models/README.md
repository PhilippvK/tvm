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
