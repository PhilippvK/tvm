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
"""Export independently evaluated TFLite tensors for per-layer and model validation."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from inspect_resnet8 import HERE, inventory


def interpreter_api():
    try:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter, OpResolverType
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter, OpResolverType
    return Interpreter, OpResolverType


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=HERE / 'sources/mlcommons-tiny/benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite')
    parser.add_argument('--output', type=Path, default=HERE / 'reference/resnet8')
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--input-npy', type=Path, help='Optional already-quantized NHWC int8 input batch')
    args = parser.parse_args()
    model = inventory(args.model, args.output)
    Interpreter, OpResolverType = interpreter_api()
    engine = Interpreter(model_path=str(args.model), num_threads=1,
        experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    engine.allocate_tensors()
    details = engine.get_input_details()
    assert len(details) == 1
    entry = details[0]
    rng = np.random.default_rng(0)
    provided = np.load(args.input_npy) if args.input_npy else None
    summary = {'model_sha256': model['sha256'], 'oracle': 'TFLite BUILTIN_REF',
        'input_origin': str(args.input_npy) if provided is not None else 'deterministic full-range random int8 (not accuracy data)',
        'samples': []}
    package = {'ai_edge_litert': 'ai-edge-litert', 'tflite_runtime': 'tflite-runtime',
        'tensorflow': 'tensorflow'}[Interpreter.__module__.split('.')[0]]
    summary['oracle_package'] = package
    try:
        summary['oracle_version'] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        summary['oracle_version'] = 'unknown distribution version'
    for sample in range(args.samples):
        if provided is None:
            info = np.iinfo(entry['dtype'])
            value = rng.integers(info.min, info.max + 1, entry['shape'], dtype=entry['dtype'])
        else:
            value = provided[sample:sample + 1]
            assert value.dtype == entry['dtype'] and np.array_equal(value.shape, entry['shape'])
        engine.set_tensor(entry['index'], value)
        engine.invoke()
        arrays = {f"tensor_{entry['index']}": value}
        # Save every operator boundary, including the final model output.
        for op in model['operators']:
            for tensor in op['inputs'] + op['outputs']:
                key = f"tensor_{tensor['index']}"
                if key not in arrays:
                    arrays[key] = engine.get_tensor(tensor['index'])
        path = args.output / f'sample{sample:02d}.npz'
        np.savez(path, **arrays)
        final = engine.get_tensor(engine.get_output_details()[0]['index'])
        summary['samples'].append({'path': path.name,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'output': final.tolist(), 'argmax': np.argmax(final, axis=-1).tolist()})
    (args.output / 'oracle.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
