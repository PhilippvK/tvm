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
"""Validate the prototype descriptor and demonstrate automatic pattern matching."""
from pathlib import Path
import numpy as np
import tvm
from tvm import te
from tensor_intrin import make_intrinsic, register

out = Path('artifacts/ime_slide')
out.mkdir(parents=True, exist_ok=True)
name = register()
desc, impl = make_intrinsic()
f = tvm.build(desc.with_attr('global_symbol', 'main'), target='llvm')
rng = np.random.default_rng(42)
a = rng.integers(-128, 128, (6, 8), dtype='int8')
b = rng.integers(-128, 128, (3, 4, 8), dtype='int8')
c = rng.integers(-100000, 100001, (4, 4), dtype='int32')
reference = c.astype('int64').copy()
for tap in range(3):
    reference += a[tap:tap+4].astype('int64') @ b[tap].astype('int64').T
args = [tvm.nd.array(x) for x in (a, b, c)]
f(*args)
np.testing.assert_array_equal(args[2].numpy(), reference)
(out / 'intrinsic-desc.tir').write_text(desc.script())
(out / 'intrinsic-impl.tir').write_text(impl.script())
A = te.placeholder((6, 8), 'int8', name='A')
B = te.placeholder((3, 4, 8), 'int8', name='B')
rx, k = te.reduce_axis((0, 3), 'rx'), te.reduce_axis((0, 8), 'k')
C = te.compute((4, 4), lambda m, n: te.sum(
    A[m+rx, k].astype('int32') * B[rx, n, k].astype('int32'), axis=[rx, k]), name='C')
sch = tvm.tir.Schedule(te.create_prim_func([A, B, C]))
block = sch.get_block('C')
loops = sch.get_loops(block)
sch.decompose_reduction(block, loops[0])
sch.tensorize(loops[0], name)
(out / 'tensorized.tir').write_text(sch.mod.script())
(out / 'tensorized.trace.py').write_text(str(sch.trace))
target = tvm.target.Target({'kind': 'llvm', 'mtriple': 'riscv64-linux-gnu',
    'mcpu': 'generic-rv64','mattr':['+m','+a','+f','+d','+c','+v','+zvl256b'], 'mabi': 'lp64d'})
module = tvm.build(sch.mod, target=target)
module.export_library(str(out / 'tensorized-unlinked.tar'))
print('PASS: independent descriptor reference, convolution pattern matching, RISC-V code generation.')
print('Extern helper still needs linking; native helper is tested separately.')
