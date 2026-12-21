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
"""Controlled v0.18.0 comparison of generic LLVM and PR18243 RVV schedule rules.

This is not a historical parent-vs-merge build. Both arms use the same LLVM,
ISA features, workload, tuning budget, seed, RPC server and correctness oracle.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import uuid
import time

import numpy as np
import tvm
from tvm import rpc, te
from tvm.meta_schedule.utils import derived_object
from tvm import meta_schedule as ms

DTYPES = {
    "u8i8": ("uint8", "int8", "int32"),
    "i8i8": ("int8", "int8", "int32"),
    "f16": ("float16", "float16", "float16"),
    "f32": ("float32", "float32", "float32"),
}


def target(cores):
    return tvm.target.Target({"kind": "llvm", "device": "riscv_cpu",
        "mtriple": "riscv64-linux-gnu", "mcpu": "generic-rv64",
        "mattr": ["+m", "+a", "+f", "+d", "+c", "+v", "+zvfh", "+zvl256b"],
        "mabi": "lp64d",  "num-cores": cores})


def workload(shape, dtypes):
    m, n, k = shape
    ad, bd, cd = dtypes
    a = te.placeholder((m, k), ad, name="A")
    b = te.placeholder((n, k), bd, name="B")
    rk = te.reduce_axis((0, k), name="k")
    c = te.compute((m, n), lambda i, j: te.sum(
        a[i, rk].astype(cd) * b[j, rk].astype(cd), axis=rk), name="dense")
    return te.create_prim_func([a, b, c])


def space(arm):
    if arm == "rvv":
        return ms.space_generator.PostOrderApply()
    return ms.space_generator.PostOrderApply(
        sch_rules=ms.schedule_rule.ScheduleRule.create("llvm"),
        postprocs=ms.postproc.Postproc.create("llvm"),
        mutator_probs=ms.mutator.Mutator.create("llvm"))


def make_cases(shape, dtypes, seed):
    m, n, k = shape
    ad, bd, cd = dtypes
    rng = np.random.default_rng(seed)
    integer = cd == "int32"
    cases = []
    for kind in ("random", "extremes", "zeros", "cancellation"):
        arrays = []
        for sh, dtype in (((m, k), ad), ((n, k), bd)):
            if integer:
                info = np.iinfo(dtype)
                if kind == "random":
                    value = rng.integers(info.min, info.max + 1, size=sh, dtype=dtype)
                elif kind == "extremes":
                    value = rng.choice([info.min, info.max], size=sh).astype(dtype)
                elif kind == "zeros":
                    value = np.zeros(sh, dtype=dtype)
                else:
                    value = np.broadcast_to(np.where(np.arange(k) % 2, info.min, info.max), sh).astype(dtype).copy()
            else:
                value = rng.normal(0, 0.125, sh).astype(dtype)
                if kind == "zeros":
                    value.fill(0)
                elif kind == "extremes":
                    value = rng.choice([-0.5, 0.5], size=sh).astype(dtype)
                elif kind == "cancellation":
                    value = np.broadcast_to(np.where(np.arange(k) % 2, -0.125, 0.125), sh).astype(dtype).copy()
            arrays.append(value)
        a, b = arrays
        if kind == 'cancellation':
            if ad == 'uint8':
                a.fill(255)
                b[:] = np.where(np.arange(k) % 2, -127, 127)
            elif integer:
                a[:] = np.where(np.arange(k) % 2, -127, 127)
                b.fill(127)
            else:
                b.fill(0.125)
        ref_dtype = "int64" if integer else "float64"
        reference = a.astype(ref_dtype) @ b.astype(ref_dtype).T
        if integer:
            assert np.max(np.abs(reference)) <= np.iinfo("int32").max, "Reference overflows int32"
        cases.append((kind, a, b, reference))
    return cases


def check(got, expected, dtype):
    if not np.all(np.isfinite(got)):
        raise AssertionError("Non-finite output")
    error = float(np.max(np.abs(got.astype("float64") - expected)))
    if dtype == "int32":
        np.testing.assert_array_equal(got.astype("int64"), expected)
    else:
        # Explicit tolerances include the output dtype's reduction/rounding error.
        rtol, atol = (0.02, 0.005) if dtype == "float16" else (0.0002, 0.00002)
        np.testing.assert_allclose(got.astype("float64"), expected, rtol=rtol, atol=atol)
    return error


def evaluate(session, artifact, cases, dtype, number, repeat, min_repeat_ms):
    name = f"dense_{uuid.uuid4().hex}.tar"
    session.upload(bytearray(Path(artifact).read_bytes()), name)
    module = session.load_module(name)
    device = session.cpu(0)
    checks = []
    for kind, a, b, expected in cases:
        x = tvm.nd.array(a, device=device)
        w = tvm.nd.array(b, device=device)
        out = tvm.nd.array(np.full(expected.shape, 7, dtype=dtype), device=device)
        module(x, w, out)
        error = check(out.numpy(), expected, dtype)
        # A second call must overwrite C, not accidentally accumulate into it.
        module(x, w, out)
        error = max(error, check(out.numpy(), expected, dtype))
        checks.append({"case": kind, "correct": True, "max_abs_error": error})
    # Time the random case after validation, excluding linking and transfers.
    _, a, b, expected = cases[0]
    x = tvm.nd.array(a, device=device)
    w = tvm.nd.array(b, device=device)
    out = tvm.nd.empty(expected.shape, dtype=dtype, device=device)
    seconds = list(module.time_evaluator(module.entry_name, device, number=number, repeat=repeat,
        min_repeat_ms=min_repeat_ms)(x, w, out).results)
    return checks, seconds


@derived_object
class CheckedRunner(ms.runner.PyRunner):
    def __init__(self, session_factory, cases, dtype, log_path):
        self.session_factory = session_factory
        self.cases = cases
        self.dtype = dtype
        self.log_path = Path(log_path)
        self.accepted = 0
        self.rejected = 0

    def run(self, inputs):
        futures = []
        for item in inputs:
            session = None
            try:
                session = self.session_factory()
                checks, seconds = evaluate(session, item.artifact_path, self.cases[:1],
                    self.dtype, number=3, repeat=1, min_repeat_ms=300)
                result = ms.runner.RunnerResult(seconds, None, time.time())
                self.accepted += 1
                row = {"correct": True, "checks": checks, "seconds": seconds}
            except Exception as exc:
                self.rejected += 1
                row = {"correct": False, "error": str(exc)}
                result = ms.runner.RunnerResult(None, str(exc), time.time())
            finally:
                # The standalone RPC server serves one session at a time.
                # Release this one BEFORE evaluating the next connection call.
                session = None
                gc.collect()
            with self.log_path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            futures.append(ms.runner.RunnerFuture(lambda: True, lambda r=result: r))
            gc.collect()
        return futures


def prepare(mod, tgt, arm, out):
    with tgt:
        return _prepare(mod, tgt, arm, out)


def _prepare(mod, tgt, arm, out):
    ctx = ms.TuneContext(mod=mod, target=tgt, space_generator=space(arm),
        rand_state=0, num_threads=1)
    designs = ctx.generate_design_space()
    (out / "design_spaces.json").write_text(json.dumps({
        "count": len(designs),
        "tensorization_spaces": sum("rvv_dot" in str(s.trace) for s in designs),
    }, indent=2))
    built = []
    for index, design in enumerate(designs):
        sch = design.copy()
        sch.enter_postproc()
        if not all(post.apply(sch) for post in ctx.space_generator.postprocs):
            continue
        module = tvm.build(sch.mod, target=tgt)
        stem = f"candidate_{index}"
        (out / f"{stem}.s").write_text(module.get_source("asm"))
        (out / f"{stem}.trace.py").write_text(str(sch.trace))
        (out / f"{stem}.json").write_text(tvm.ir.save_json(sch.mod))
        module.export_library(str(out / f"{stem}.tar"))
        built.append({"index": index, "tensorized": "rvv_dot" in str(sch.trace)})
        if arm == "baseline" or built[-1]["tensorized"]:
            break
    if not built or (arm == "rvv" and not any(x["tensorized"] for x in built)):
        raise RuntimeError(f"No compilable {arm} candidate; inspect design spaces")
    return built


def restore_tuning(mod, tgt, out, budget, cost_model):
    """Restore measured records, warm the cost model, and preserve the total budget."""
    # JSONDatabase replays tensorization traces while loading its records.
    if tvm.target.codegen.target_has_features('v', tgt):
        from tvm.tir.tensor_intrin.riscv_cpu import register_riscv_intrinsics
        register_riscv_intrinsics(tgt)
    database = ms.database.JSONDatabase(work_dir=str(out / 'tuning'))
    records = database.get_all_tuning_records()
    count = len(records)
    checks_path = out / 'candidate_checks.jsonl'
    checks = [json.loads(line) for line in checks_path.read_text().splitlines()] if checks_path.exists() else []
    if count > budget:
        raise ValueError(f'{out}: existing {count} records exceed budget {budget}')
    # Failed correctness checks count toward the budget too. MetaSchedule commits
    # them with the 1e10-second failure sentinel, never as valid timing samples.
    valid_records = sum(bool(record.run_secs) and max(float(value) for value in record.run_secs) < 1e9
        for record in records)
    if len(checks) != count or sum(bool(row['correct']) for row in checks) != valid_records:
        raise ValueError(f'{out}: cannot establish the previous trial budget from records/checks')
    model = ms.cost_model.CostModel.create(cost_model, num_tuning_cores=4, tree_method='auto')
    if records:
        context = ms.TuneContext(mod=mod, target=tgt, num_threads=4)
        model.update(context, [record.as_measure_candidate() for record in records],
            [ms.runner.RunnerResult([float(value) for value in record.run_secs], None, None) for record in records])
    return database, model, count, budget - count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", required=True, help="M,N,K; do not infer PR dimensions from FLOP count")
    parser.add_argument("--dtype", choices=DTYPES, default="u8i8")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument("--cores", type=int, default=8, help="Match TVM_NUM_THREADS on the server; PR used 8")
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cost-model", choices=["xgb", "random"], default="xgb")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument('--resume', action='store_true')
    parser.add_argument("--output", type=Path, default=Path("artifacts/pr18243/dense"))
    args = parser.parse_args()
    shape = tuple(map(int, args.shape.split(",")))
    assert len(shape) == 3 and min(shape) > 0
    dtypes = DTYPES[args.dtype]
    tgt = target(args.cores)
    root = args.output / f'{args.dtype}_{"x".join(map(str, shape))}_seed{args.seed}'
    root.mkdir(parents=True, exist_ok=True)
    metadata = {"comparison": "v0.18.0 generic LLVM rules vs RVV rules (not historical commits)",
        "shape_mnk": shape, "dtypes": dtypes, "flop": 2 * np.prod(shape).item(),
        "target": str(tgt), "trials_per_arm": args.trials, "seed": args.seed,
        "cost_model": args.cost_model, "tvm_version": tvm.__version__,
        "llvm_version": tvm.target.codegen.llvm_version_major(),
        "board_environment_verified": False,
        "historical_pr_shape_verified": shape == (512, 512, 512),
        "tuning_evaluator": {"number": 3, "repeat": 1, "min_repeat_ms": 300}}
    from tvm.tir.tensor_intrin import riscv_cpu
    metadata["rvv_implementation"] = hashlib.sha256(Path(riscv_cpu.__file__).read_bytes()).hexdigest()
    metadata['correctness'] = {
        'oracle': 'NumPy int64 exact dot or float64 dot',
        'float16': {'rtol': 0.02, 'atol': 0.005},
        'float32': {'rtol': 0.0002, 'atol': 0.00002},
        'int32': 'exact; int32 overflow rejected',
        'candidate_gate': 'random full-range integer or normalized floating input, two calls',
        'winner_gate': 'random, extrema, zeros, cancellation; paired re-measurement'}
    reference = Path(__file__).parent / 'reference/riscv64-dense-relax-metaschedule.py'
    if reference.exists():
        metadata['pr_reference_script_sha256'] = hashlib.sha256(reference.read_bytes()).hexdigest()
    else:
        metadata['historical_pr_shape_verified'] = False
    metadata['build_info'] = {key: value for key, value in tvm.support.libinfo().items()
        if 'LLVM' in key or 'GIT' in key or key == 'USE_RPC'}
    feature_source = Path(tvm.__file__).resolve().parents[2] / 'src/meta_schedule/feature_extractor/per_store_feature.cc'
    metadata['feature_extractor_source_sha256'] = hashlib.sha256(feature_source.read_bytes()).hexdigest()
    config_path = root / 'config.json'
    if args.resume and config_path.exists():
        previous = json.loads(config_path.read_text())
        if previous.get("rvv_implementation", "upstream") != metadata["rvv_implementation"]:
            raise ValueError("Resume RVV implementation mismatch; use a fresh output directory")
        normalized = json.loads(json.dumps(metadata))
        for key in ('shape_mnk', 'dtypes', 'target', 'trials_per_arm', 'seed', 'cost_model', 'llvm_version'):
            if previous[key] != normalized[key]:
                raise ValueError(f'Resume configuration mismatch: {key}')
        backup = root / 'config.before-resume.json'
        if not backup.exists():
            backup.write_text(config_path.read_text())
        metadata['resumed'] = True
    elif not args.prepare_only and any((root / arm / 'tuning').exists() for arm in ('baseline', 'rvv')):
        raise FileExistsError('Existing tuning data; use --resume or choose a fresh --output')
    (root / "config.json").write_text(json.dumps(metadata, indent=2))
    mod = workload(shape, dtypes)
    results_path = root / 'results.json'
    results = json.loads(results_path.read_text()) if args.resume and results_path.exists() else {}
    if not args.prepare_only:
        session_factory = lambda: rpc.connect(args.host, args.port, session_timeout=300)
        preflight = session_factory()
        actual_threads = preflight.get_function('runtime.NumThreads')()
        if actual_threads != args.cores:
            raise RuntimeError(f'RPC runtime uses {actual_threads} threads but --cores={args.cores}. '
                'Match --cores to the server or restart it with TVM_NUM_THREADS set before startup.')
        metadata['rpc_runtime_threads'] = actual_threads
        (root / 'config.json').write_text(json.dumps(metadata, indent=2))
        del preflight
        gc.collect()
        cases = make_cases(shape, dtypes, args.seed)
    for arm in ("baseline", "rvv"):
        out = root / arm
        out.mkdir(exist_ok=True)
        if args.prepare_only:
            results[arm] = prepare(mod, tgt, arm, out)
            continue
        if args.resume and results.get(arm, {}).get('correct') and (out / 'winner.json').exists():
            print(f'Reusing completed {arm} arm', flush=True)
            continue
        runner = CheckedRunner(session_factory, cases, dtypes[2], out / "candidate_checks.jsonl")
        existing, remaining = 0, args.trials
        database, model = 'json', args.cost_model
        if args.resume and (out / 'tuning').exists():
            with tgt:
                database, model, existing, remaining = restore_tuning(mod, tgt, out, args.trials, args.cost_model)
            print(f'{arm}: restored {existing} records; {remaining} trials remain', flush=True)
        if remaining:
            with tgt:
                database = ms.tir_integration.tune_tir(mod, tgt, str(out / "tuning"), remaining,
                    max_trials_per_task=remaining, num_trials_per_iter=min(16, remaining),
                    builder=ms.builder.LocalBuilder(max_workers=4), runner=runner, database=database,
                    space=space(arm), cost_model=model, seed=args.seed, num_tuning_cores=4)
        sch = ms.tir_integration.compile_tir(database, mod, tgt)
        if sch is None:
            results[arm] = {"correct": False, "status": "no_correct_candidate",
                "database_records": len(database), "budget_exhausted": remaining == 0 or len(database) >= args.trials}
            results["status"] = "correctness_failed"
            results["pr_tensorization_comparison_valid"] = False
            results.pop("speedup", None)
            results_path.write_text(json.dumps(results, indent=2))
            print(f"{arm}: no correct candidate; results recorded in {results_path}", flush=True)
            return
        module = tvm.build(sch.mod, target=tgt)
        (out / "winner.trace.py").write_text(str(sch.trace))
        (out / "winner.tir").write_text(sch.mod.script())
        (out / "winner.json").write_text(tvm.ir.save_json(sch.mod))
        (out / "winner.s").write_text(module.get_source("asm"))
        archive = out / "winner.tar"
        module.export_library(str(archive))
        checks, seconds = evaluate(session_factory(), archive, cases, dtypes[2], 10, 10, 200)
        results[arm] = {"correct": True, "checks": checks, "seconds": seconds,
            "median_seconds": float(np.median(seconds)),
            "tensorized": "rvv_dot" in str(sch.trace), 'restored_records': existing,
            'database_records': len(database)}
        (root / "results.json").write_text(json.dumps(results, indent=2))
    if not args.prepare_only:
        # Re-measure saved winners in alternating order after BOTH tuning jobs.
        # Do not compare only an early baseline measurement with a later RVV one.
        for arm in ('baseline', 'rvv'):
            results[arm]['paired_rounds'] = []
        for round_index in range(3):
            order = ('baseline', 'rvv') if round_index % 2 == 0 else ('rvv', 'baseline')
            for arm in order:
                checks, seconds = evaluate(session_factory(), root / arm / 'winner.tar',
                    cases, dtypes[2], 10, 5, 200)
                results[arm]['paired_rounds'].append({'round': round_index,
                    'checks': checks, 'seconds': seconds})
        for arm in ('baseline', 'rvv'):
            seconds = [value for row in results[arm]['paired_rounds'] for value in row['seconds']]
            results[arm]['seconds'] = seconds
            results[arm]['median_seconds'] = float(np.median(seconds))
        results["speedup"] = results["baseline"]["median_seconds"] / results["rvv"]["median_seconds"]
        results["rvv_tensorization_used"] = results["rvv"]["tensorized"]
        results["pr_tensorization_comparison_valid"] = (
            results['rvv']['tensorized'] and not results['baseline']['tensorized'])
    (root / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
