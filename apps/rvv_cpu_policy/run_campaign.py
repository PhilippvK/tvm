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
"""Run correctness-gated PR dense, ResNet8 per-layer, and end-to-end RPC comparisons.

Use a TVM 0.18 RPC server. Defaults are 256 trials and eight runtime threads.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np
import tvm
from tvm import rpc, relax

from benchmark_dense import target
from tvm.tir.tensor_intrin import riscv_cpu

HERE = Path(__file__).resolve().parent
from resnet8_model import build_graph, compile_model, validate_vm, fc_as_conv


def shape_of_layer(layer):
    conv = fc_as_conv(layer) if layer['kind'] == 'FULLY_CONNECTED' else layer
    return (int(np.prod(conv['outputs'][0]['shape'][:3])),
        conv['outputs'][0]['shape'][3], int(np.prod(conv['inputs'][1]['shape'][1:])))


def dense_directory(output, dtype, shape, seed):
    return output / f'{dtype}_{"x".join(map(str, shape))}_seed{seed}'


def tune(args, dtype, shape):
    folder = dense_directory(args.output / 'gemms', dtype, shape, args.seed)
    if args.resume and (folder / 'results.json').exists():
        config = json.loads((folder / 'config.json').read_text())
        assert config['trials_per_arm'] == args.trials and config['cost_model'] == args.cost_model
        assert config.get('rvv_implementation', 'upstream') == hashlib.sha256(Path(riscv_cpu.__file__).read_bytes()).hexdigest(), 'Resume implementation mismatch'
        assert config['target'] == str(target(args.cores)), 'Resume target mismatch'
        result = json.loads((folder / 'results.json').read_text())
        if result.get('status') == 'correctness_failed':
            return folder
        if 'speedup' in result and all((folder / arm / 'winner.json').exists() for arm in ('baseline', 'rvv')):
            return folder
    if not args.resume and any((folder / arm / 'tuning').exists() for arm in ('baseline', 'rvv')):
        raise FileExistsError(f'Incomplete/existing tuning job: {folder}. '
            'Choose a fresh --output directory, or use --resume for fully completed jobs. '
            'Refusing to silently add trials to an existing budget.')
    cmd = [sys.executable, str(HERE / 'benchmark_dense.py'), '--shape', ','.join(map(str, shape)),
        '--dtype', dtype, '--host', args.host, '--port', str(args.port), '--cores', str(args.cores),
        '--trials', str(args.trials), '--seed', str(args.seed), '--cost-model', args.cost_model,
        '--output', str(args.output / 'gemms')]
    if args.resume:
        cmd.append('--resume')
    folder.mkdir(parents=True, exist_ok=True)
    print('Tuning', dtype, shape, 'log:', folder / 'run.log', flush=True)
    log_path = folder / 'run.log'
    with log_path.open('a' if args.resume else 'w') as stream:
        try:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            tail = '\n'.join(log_path.read_text().splitlines()[-15:])
            raise RuntimeError(f'GEMM job failed; full log: {log_path}\n{tail}') from exc
    return folder


def timer(vm, function, values, device, suffix):
    # Bind inputs and suppress result transfers inside measured RPC invocations.
    saved = f'benchmark_{suffix}'
    vm.save_function(function, saved, *values, include_return=False)
    return list(vm.time_evaluator(saved, device, number=10, repeat=5, min_repeat_ms=200)().results)


def run_models(args, session, model, directory):
    results = {'model_sha256': model['sha256'],
        'lowering': 'integer im2col/GEMM/conv Q31 requantization/ADD/pool; LiteRT-reference FP64 FC requantization; FP32 softmax',
        'input_origin': json.loads((directory / 'oracle.json').read_text())['input_origin'],
        'graph_timing_includes_packing_requantization_dispatch': True,
        'per_layer': [], 'end_to_end': {}, 'correctness': {}}
    oracle_path = directory / 'oracle.json'
    results['oracle_manifest_sha256'] = hashlib.sha256(oracle_path.read_bytes()).hexdigest()
    results['oracle_samples'] = len(json.loads(oracle_path.read_text())['samples'])
    dense_layers = [layer for layer in model['operators'] if layer['kind'] in ('CONV_2D', 'FULLY_CONNECTED')]
    folders = {shape: tune(args, 'u8i8', shape) for shape in sorted(set(map(shape_of_layer, dense_layers)))}
    vms = {}
    device = session.cpu(0)
    for arm in ('baseline', 'rvv'):
        scheduled = {}
        tensorized = {}
        for layer in dense_layers:
            folder = folders[shape_of_layer(layer)]
            scheduled[layer['operator_index_0based']] = tvm.ir.load_json((folder / arm / 'winner.json').read_text())['main']
            row = json.loads((folder / 'results.json').read_text())[arm]
            tensorized[str(layer['operator_index_0based'])] = row['tensorized']
        output = args.output / 'resnet8' / arm
        output.mkdir(parents=True, exist_ok=True)
        graph = build_graph(model, directory, scheduled)
        (output / 'model.relax').write_text(graph.script())
        executable = compile_model(graph, target(args.cores))
        archive = output / 'model.tar'
        executable.export_library(str(archive))
        remote_name = f'resnet8_{arm}_{uuid.uuid4().hex}.tar'
        session.upload(bytearray(archive.read_bytes()), remote_name)
        vm = relax.VirtualMachine(session.load_module(remote_name), device)
        checks = validate_vm(vm, device, model, directory)
        (output / 'correctness.json').write_text(json.dumps(checks, indent=2) + '\n')
        if any(not row['exact'] for row in checks):
            raise AssertionError(f'{arm} model failed TFLite bit-exactness gate; see {output}')
        results['correctness'][arm] = {'checks': len(checks), 'all_exact': True, 'gemm_tensorized_by_operator': tensorized}
        vms[arm] = vm
    # Both arms have now passed every operator boundary and the final-output gate.
    sample = np.load(directory / 'sample00.npz')
    for layer in model['operators']:
        index = layer['operator_index_0based']
        inputs = layer['inputs'][:1] if layer['kind'] in ('CONV_2D', 'FULLY_CONNECTED', 'RESHAPE') else layer['inputs']
        values = [tvm.nd.array(sample[f"tensor_{x['index']}"], device=device) for x in inputs]
        row = {'operator_index_0based': index, 'kind': layer['kind'],
            'conv_number_1based': layer.get('conv_number_1based'), 'correct_both_arms': True}
        row['pr_tensorization_attribution_eligible'] = (
            results['correctness']['rvv']['gemm_tensorized_by_operator'].get(str(index), False)
            and not results['correctness']['baseline']['gemm_tensorized_by_operator'].get(str(index), False))
        order = ('baseline', 'rvv') if index % 2 == 0 else ('rvv', 'baseline')
        for arm in order:
            seconds = timer(vms[arm], f'layer{index:02d}', values, device, f'{arm}_layer{index}')
            row[arm] = {'seconds': seconds, 'median_seconds': float(np.median(seconds))}
        row['speedup'] = row['baseline']['median_seconds'] / row['rvv']['median_seconds']
        results['per_layer'].append(row)
        (args.output / 'resnet8/results.json').write_text(json.dumps(results, indent=2) + '\n')
    main_input = tvm.nd.array(sample[f"tensor_{model['inputs'][0]['index']}"], device=device)
    rounds = {arm: [] for arm in vms}
    for repeat in range(3):
        order = ('baseline', 'rvv') if repeat % 2 == 0 else ('rvv', 'baseline')
        for arm in order:
            seconds = timer(vms[arm], 'main', [main_input], device, f'{arm}_model_round{repeat}')
            rounds[arm].append(seconds)
    for arm in rounds:
        seconds = [value for row in rounds[arm] for value in row]
        results['end_to_end'][arm] = {'paired_round_seconds': rounds[arm],
            'median_seconds': float(np.median(seconds))}
    results['end_to_end']['speedup'] = results['end_to_end']['baseline']['median_seconds'] / results['end_to_end']['rvv']['median_seconds']
    (args.output / 'resnet8/results.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=9090)
    parser.add_argument('--cores', type=int, default=8)
    parser.add_argument('--trials', type=int, default=256)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cost-model', choices=['xgb', 'random'], default='xgb')
    parser.add_argument('--suite', choices=['dense', 'resnet8', 'all'], default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--references', type=Path, default=HERE / 'reference/resnet8-validation32')
    parser.add_argument('--output', type=Path, default=Path('artifacts/pr18243/campaign'))
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    session = rpc.connect(args.host, args.port, session_timeout=1800)
    runtime_threads = session.get_function('runtime.NumThreads')()
    if runtime_threads != args.cores:
        raise RuntimeError(f'Server runtime threads={runtime_threads}; expected --cores={args.cores}')
    # Close preflight before tuning: the standalone server serializes active sessions.
    del session
    import gc
    gc.collect()
    results = {'comparison': 'TVM v0.18.0 generic LLVM vs RVV scheduling rules',
        'historical_commit_reproduction': False, 'seed': args.seed,
        'trials_per_unique_gemm_per_arm': args.trials, 'runtime_threads': runtime_threads,
        'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'target': str(target(args.cores)), 'dense': {}}
    if args.suite in ('dense', 'all'):
        for dtype in ('u8i8', 'f16', 'f32'):
            folder = tune(args, dtype, (512, 512, 512))
            results['dense'][dtype] = json.loads((folder / 'results.json').read_text())
            (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
            if results['dense'][dtype].get('status') == 'correctness_failed':
                print('Campaign stopped at correctness failure; no speedup claimed. Results:', args.output / 'results.json')
                return
    if args.suite in ('resnet8', 'all'):
        directory = args.references.resolve()
        model = json.loads((directory / 'model.json').read_text())
        # Tune before holding the model benchmark's direct RPC session open.
        layers = [x for x in model['operators'] if x['kind'] in ('CONV_2D', 'FULLY_CONNECTED')]
        for shape in sorted(set(map(shape_of_layer, layers))):
            folder = tune(args, 'u8i8', shape)
            if json.loads((folder / 'results.json').read_text()).get('status') == 'correctness_failed':
                results['resnet8'] = {'status': 'blocked_by_incorrect_gemm', 'gemm': str(folder)}
                (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
                print('Model comparison blocked by incorrect GEMM:', folder)
                return
        args.resume = True
        session = rpc.connect(args.host, args.port, session_timeout=1800)
        results['resnet8'] = run_models(args, session, model, directory)
    results['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print('Results:', args.output / 'results.json')


if __name__ == '__main__':
    main()
