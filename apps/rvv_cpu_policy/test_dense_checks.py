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
"""Exercise the numerical gate locally without network or a RISC-V emulator."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import tvm
from tvm import rpc, te
from tvm import meta_schedule as ms

from benchmark_dense import DTYPES, CheckedRunner, check, evaluate, make_cases, workload


class CorrectnessGateTests(unittest.TestCase):
    def test_tuning_integration(self):
        from benchmark_dense import space, restore_tuning
        shape = (4, 8, 16)
        dtypes = DTYPES['u8i8']
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'baseline'
            out.mkdir()
            mod = workload(shape, dtypes)
            runner = CheckedRunner(rpc.LocalSession, make_cases(shape, dtypes, 0),
                'int32', out / 'candidate_checks.jsonl')
            tgt = tvm.target.Target({'kind': 'llvm', 'num-cores': 1})
            with tgt:
                db = ms.tir_integration.tune_tir(mod, tgt, str(out / 'tuning'), 2,
                    max_trials_per_task=2, num_trials_per_iter=2,
                    builder=ms.builder.LocalBuilder(max_workers=1), runner=runner,
                    space=space('baseline'), cost_model='xgb', seed=0, num_tuning_cores=1)
                db, model, count, remaining = restore_tuning(mod, tgt, out, 4, 'xgb')
                self.assertEqual((count, remaining), (2, 2))
                db = ms.tir_integration.tune_tir(mod, tgt, str(out / 'tuning'), remaining,
                    max_trials_per_task=remaining, num_trials_per_iter=remaining,
                    builder=ms.builder.LocalBuilder(max_workers=1), runner=runner,
                    database=db, space=space('baseline'), cost_model=model, seed=0, num_tuning_cores=1)
                self.assertEqual(len(db), 4)
            self.assertIsNotNone(ms.tir_integration.compile_tir(db, mod, tgt))

    def test_integer_and_fp32_local_kernels(self):
        for name in ('u8i8', 'i8i8', 'f16', 'f32'):
            with self.subTest(dtype=name), tempfile.TemporaryDirectory() as tmp:
                dtypes = DTYPES[name]
                shape = (4, 8, 16)
                cases = make_cases(shape, dtypes, 42)
                module = tvm.build(workload(shape, dtypes), target='llvm')
                archive = Path(tmp) / 'good.tar'
                module.export_library(str(archive))
                checks, seconds = evaluate(rpc.LocalSession(), archive, cases, dtypes[2], 1, 2, 0)
                self.assertEqual(len(checks), 4)
                self.assertEqual(len(seconds), 2)

    def test_bad_candidate_is_not_accepted(self):
        shape = (4, 8, 16)
        dtypes = DTYPES['u8i8']
        a = te.placeholder((4, 16), 'uint8', name='A')
        b = te.placeholder((8, 16), 'int8', name='B')
        c = te.compute((4, 8), lambda i, j: tvm.tir.const(0, 'int32'), name='bad')
        bad = tvm.build(te.create_prim_func([a, b, c]), target='llvm')
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'bad.tar'
            bad.export_library(str(archive))
            runner = CheckedRunner(rpc.LocalSession, make_cases(shape, dtypes, 42), 'int32', Path(tmp) / 'checks.jsonl')
            result = runner.run([ms.runner.RunnerInput(str(archive), 'cpu', [])])[0].result()
            self.assertIsNotNone(result.error_msg)
            self.assertIsNone(result.run_secs)

    def test_nonfinite_float_output_rejected(self):
        for value in (np.nan, np.inf):
            with self.assertRaises(AssertionError):
                check(np.array([value]), np.array([0.0]), 'float32')


if __name__ == '__main__':
    unittest.main()
