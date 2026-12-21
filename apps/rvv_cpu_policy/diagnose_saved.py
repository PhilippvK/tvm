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
"""Replay representative saved schedules without tuning or changing correctness gates."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import tvm
from tvm import rpc
from tvm import meta_schedule as ms

from benchmark_dense import DTYPES, make_cases, target


def fp16_references(a, b):
    """Two explicit serial K-order semantics, not an oracle for reassociated schedules."""
    separate = np.zeros((a.shape[0], b.shape[0]), dtype='float16')
    fused = separate.copy()
    for k in range(a.shape[1]):
        # Half inputs multiply exactly in float32; round at the specified steps.
        product = a[:, k:k+1].astype('float32') * b[:, k].astype('float32')[None, :]
        separate = (separate.astype('float32') + product.astype('float16').astype('float32')).astype('float16')
        fused = (fused.astype('float32') + product).astype('float16')
    return {'serial_fp16_multiply_then_add': separate, 'serial_fp16_fma': fused}


def compare(got, expected):
    delta = np.abs(got.astype('float64') - expected.astype('float64'))
    return {'exact_elements': int(np.count_nonzero(delta == 0)), 'elements': int(delta.size),
        'max_abs_error': float(delta.max()), 'rms_error': float(np.sqrt(np.mean(delta**2)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=Path('artifacts/pr18243/campaign'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/pr18243/saved-diagnostics'))
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=9090)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--serial-outer-loops', action='store_true',
        help='Replay only the failed integer schedule with surrounding vectorized loops made serial')
    args = parser.parse_args()
    if args.serial_outer_loops:
        args.output = args.output / "serial-outer-loops"
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'no_retuning': True, 'cases': [], 'warning':
        'FP16 serial references diagnose rounding; disagreement alone does not establish a compiler bug.'}
    for dtype, arm, states in [('u8i8', 'rvv', (True, False)), ('f16', 'baseline', (False,))]:
        if args.serial_outer_loops:
            if dtype != 'u8i8':
                continue
            states = (False,)
        folder = args.campaign / 'gemms' / f'{dtype}_512x512x512_seed0'
        if not (folder / arm / "tuning").is_dir():
            continue
        config = json.loads((folder / 'config.json').read_text())
        tgt = tvm.target.Target(config['target'])
        implementation = config.get('rvv_implementation', 'upstream')
        from tvm.tir.tensor_intrin import riscv_cpu
        if implementation != hashlib.sha256(Path(riscv_cpu.__file__).read_bytes()).hexdigest():
            raise ValueError("Intrinsic implementation differs from the saved campaign")
        riscv_cpu.register_riscv_intrinsics(tgt)
        database = ms.database.JSONDatabase(work_dir=str(folder / arm / 'tuning'))
        records = database.get_all_tuning_records()
        for valid in states:
            # Use timing sentinel, not positional correspondence with runner logs:
            # database readers may reorder records.
            match = next(((i, r) for i, r in enumerate(records)
                if (bool(r.run_secs) and max(map(float, r.run_secs)) < 1e9) == valid), None)
            if match is None:
                continue
            index, record = match
            label = f'{dtype}_{arm}_{"passing" if valid else "failing"}_record{index}'
            out = args.output / label
            out.mkdir(exist_ok=True)
            sch = record.as_measure_candidate().sch
            changed_loops = [0]
            if args.serial_outer_loops:
                trace = sch.trace
                instructions = [inst for inst in trace.insts if inst.kind.name != 'Vectorize']
                changed_loops[0] = len(trace.insts) - len(instructions)
                modified_trace = tvm.tir.schedule.Trace(instructions, trace.decisions)
                sch = tvm.tir.Schedule(record.workload.mod)
                modified_trace.apply_to_schedule(sch, remove_postproc=False)
            (out / 'schedule.trace.py').write_text(str(sch.trace))
            (out / 'schedule.tir').write_text(sch.mod.script())
            (out / 'lowered-match-buffers.tir').write_text(
                tvm.tir.transform.LowerMatchBuffer()(sch.mod).script())
            module = tvm.build(sch.mod, target=tgt)
            archive = out / 'kernel.tar'
            module.export_library(str(archive))
            (out / 'kernel.s').write_text(module.get_source('asm'))
            row = {'label': label, 'record_index_in_loaded_database': index,
                'previously_passed_gate': valid, 'implementation': implementation,
                'trace_sha256': hashlib.sha256(str(sch.trace).encode()).hexdigest(),
                'tensorized': 'llvm.riscv.' in sch.mod.script(),
                'outer_vectorized_loops_made_serial': changed_loops[0], 'inputs': []}
            if not args.prepare_only:
                session = rpc.connect(args.host, args.port, session_timeout=300)
                name = f'diagnostic_{uuid.uuid4().hex}.tar'
                session.upload(bytearray(archive.read_bytes()), name)
                remote = session.load_module(name)
                device = session.cpu(0)
                cases = make_cases(tuple(config['shape_mnk']), DTYPES[dtype], config['seed'])
                if dtype == 'u8i8':
                    m, n, k = config['shape_mnk']
                    a = ((np.arange(m)[:, None] * 3 + np.arange(k)[None, :] * 5) % 251).astype('uint8')
                    b = ((np.arange(n)[:, None] * 7 + np.arange(k)[None, :] * 11) % 251 - 125).astype('int8')
                    cases.append(('row_column_pattern', a, b, a.astype('int64') @ b.astype('int64').T))
                for kind, a, b, ref in cases:
                    x, w = [tvm.nd.array(v, device=device) for v in (a, b)]
                    y = tvm.nd.array(np.full(ref.shape, 7, dtype=DTYPES[dtype][2]), device=device)
                    remote(x, w, y)
                    got = y.numpy()
                    remote(x, w, y)
                    item = {'input': kind, 'overwrite_exact': bool(np.array_equal(got, y.numpy())),
                        'against_high_precision': compare(got, ref)}
                    arrays = {'a': a, 'b': b, 'got': got, 'high_precision': ref}
                    if dtype == 'f16':
                        refs = fp16_references(a, b)
                        item['fp16_references'] = {key: compare(got, val) for key, val in refs.items()}
                        arrays.update(refs)
                        tolerance = 0.005 + 0.02 * np.abs(ref)
                        bad = np.argwhere(np.abs(got.astype('float64') - ref) > tolerance)
                        item['original_gate_failures'] = len(bad)
                        item['first_failures'] = [{'index': pos.tolist(), 'actual': float(got[tuple(pos)]),
                            'high_precision': float(ref[tuple(pos)]),
                            **{key: float(val[tuple(pos)]) for key, val in refs.items()}} for pos in bad[:8]]
                    np.savez_compressed(out / f'{kind}.npz', **arrays)
                    row['inputs'].append(item)
                del x, w, y, remote, device, session
                gc.collect()
            (out / 'report.json').write_text(json.dumps(row, indent=2) + '\n')
            report['cases'].append(row)
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print('Saved', out / 'report.json', flush=True)
    if not report['cases']:
        raise ValueError('No matching records found for 512-cubed seed 0')
    print('Report:', args.output / 'report.json')


if __name__ == '__main__':
    main()
