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

"""Check offline XGBoost coverage, compatibility and source-level holdouts."""

from dataclasses import replace
import json

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms
from tvm.flex.dispatch import features, space

from compiler_fixtures import CPU, extract, get_task, one_dense
from test_tuning_features import measure, option_cases


def result(value):
    return ms.runner.RunnerResult([float(value), float(value) * 1.1], None, 1.0)


@pytest.mark.parametrize("mode", ["stock", "constant", "kernel"])
def test_warmup_and_trained_reload(tmp_path, mode):
    ctx, candidates = option_cases(tmp_path)
    model = features.model(ctx.target, mode, warmup=2, seed=13)
    assert isinstance(model, ms.cost_model.CostModel)
    assert isinstance(model.native, ms.cost_model.XGBModel)
    cold = model.predict(ctx, candidates)
    assert cold.shape == (2,) and np.isfinite(cold).all()
    file = str(tmp_path / "snapshot.bin")
    model.save(file)
    restored = features.model(ctx.target, mode, warmup=2, seed=13)
    restored.load(file)
    np.testing.assert_array_equal(restored.predict(ctx, candidates), cold)
    results = [result(3e-5), result(2e-5)]
    restored.update(ctx, candidates, results)
    assert restored.native.data_size == (0 if mode == "stock" else 2)
    scores = restored.predict(ctx, candidates)
    assert scores.shape == (2,) and np.isfinite(scores).all()
    if mode == "stock":
        np.testing.assert_array_equal(scores, cold)
    else:
        assert restored.native.booster is not None
        np.testing.assert_array_equal(scores[::-1], restored.predict(ctx, candidates[::-1]))
    restored.save(file)
    model.load(file)
    np.testing.assert_array_equal(model.predict(ctx, candidates), scores)
    assert model.native.data_size == restored.native.data_size
    model.update(ctx, candidates, results)
    assert model.native.data_size == 2 * restored.native.data_size


def test_scalar_and_mixed_missing_stock_rows(tmp_path):
    spaces = space.create(extract(one_dense()), seed=7)
    ctx = spaces.for_task(get_task(spaces.extraction, "call0.scalar").id).context
    base = measure(ctx.generate_design_space()[0])
    from tvm.flex.target import resolve
    from tvm.flex.intrin.tensorize import register, tensorized_tile

    tile = tensorized_tile(register(resolve(ctx.target), "i8_multi4"))
    missing = measure(tvm.tir.Schedule(tile))
    stock = features.model(ctx.target, "stock", warmup=1)
    stock.update(ctx, [missing, base], [result(0.01), result(0.005)])
    assert stock.native.data_size == 1
    scores = stock.predict(ctx, [base, missing])
    assert scores.shape == (2,) and np.isfinite(scores).all()
    assert scores[0] == stock.predict(ctx, [base])[0]
    assert stock.predict(ctx, []).shape == (0,)


def test_refuse_invalid_samples_scope_and_model_archives(tmp_path):
    ctx, candidates = option_cases(tmp_path)
    model = features.model(ctx.target, seed=5)
    wrong = ms.TuneContext(target=tvm.target.Target(CPU), mod=ctx.mod, num_threads=1)
    with pytest.raises(ValueError, match="deployment"):
        model.predict(wrong, candidates)
    for bad in (
        [],
        [result(-1)] * 2,
        [result(float("nan"))] * 2,
        [ms.runner.RunnerResult([], "failed", 1.0)] * 2,
    ):
        with pytest.raises(ValueError, match="result|positive"):
            model.update(ctx, candidates, bad)
    assert model.native.data_size == 0
    file = str(tmp_path / "model.npz")
    model.save(file)
    for other in (
        features.model(ctx.target, "constant", seed=5),
        features.model(CPU, seed=5),
        features.model(ctx.target, seed=4),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            other.load(file)
    with np.load(file, allow_pickle=False) as archive:
        arrays = dict(archive)
    meta = json.loads(str(arrays["metadata"]))
    meta["schema"]["base_width"] += 1
    arrays["metadata"] = np.array(json.dumps(meta))
    np.savez(file, **arrays)
    with pytest.raises(ValueError, match="incompatible|width|columns"):
        model.load(file)
    assert model.native.data_size == 0


def examples():
    E = features.Example
    return (
        E("a", "net1", "dense", "r1", "cpu1"),
        E("b", "net1", "conv", "r2", "cpu1"),
        E("c", "net2", "conv", "r3", "cpu1"),
        E("d", "net3", "add", "r3", "cpu1"),
        E("e", "net4", "pool", "r4", "cpu1"),
        E("f", "net5", "group", "r5", "cpu2"),
        E("g", "net5", "group", "r5", "cpu1"),
    )


def test_split_keeps_transitive_owners_and_reserves_unseen_targets():
    examples1 = examples()
    result1 = features.split(examples1, seed=3)
    assert result1 == features.split(examples1[::-1], seed=3)
    assert result1 == features.Split.from_json(result1.to_json())
    assert result1.train and result1.validation
    assert {result1.train, result1.validation} == {("a", "b", "c", "d"), ("e",)}
    assert result1.target_test == ("f",) and result1.excluded == ("g",)
    assert result1.held_targets == ("cpu2",)
    assert not result1.issues
    forced = features.split(examples1, held_targets=("cpu1",))
    assert not forced.train and forced.issues
    assert forced.excluded == ("f",)
    single = features.split(examples1[:4])
    assert single.train == ("a", "b", "c", "d") and single.issues
    with pytest.raises(ValueError, match="duplicate"):
        features.split(examples1 + (examples1[0],))
    with pytest.raises(ValueError, match="target"):
        features.split(examples1, held_targets=("absent",))
    with pytest.raises(ValueError, match="fraction"):
        features.split(examples1, fraction=1.0)
    no_target = features.split(examples1, held_targets=())
    assert not no_target.target_test and not no_target.excluded
    assert set(no_target.train + no_target.validation) == set("abcdefg")
    with pytest.raises(ValueError, match="duplicate"):
        replace(no_target, validation=no_target.train)


def test_worker_reads_model_and_final_tir_without_tensor_intrin_registration(tmp_path):
    import os
    import subprocess
    import sys

    from tvm.flex.intrin.tensorize import register
    from tvm.flex.target import resolve

    ctx, samples = option_cases(tmp_path)
    names = [register(resolve(ctx.target), key).name for key in ("i8_multi4", "unrolled")]
    predictor = features.model(ctx.target, warmup=1)
    predictor.update(ctx, samples, [result(0.001), result(0.003)])
    predictor.save(str(tmp_path / "study.npz"))
    request = dict(
        names=names,
        target=str(ctx.target),
        modules=[tvm.ir.save_json(s.sch.mod) for s in samples],
        expected=predictor.predict(ctx, samples).tolist(),
    )
    (tmp_path / "replay.json").write_text(json.dumps(request))
    command = """
import json
from pathlib import Path
import numpy as np
import tvm
from tvm import tir,meta_schedule as ms
from tvm.flex.dispatch import features
data=json.loads(Path("replay.json").read_text())
target=tvm.target.Target(data["target"])
def unused():
    return all(tir.TensorIntrin.get(n,allow_missing=True) is None for n in data["names"])
assert unused()
modules=[tvm.ir.load_json(m) for m in data["modules"]]
ctx=ms.TuneContext(target=target,mod=modules[0],num_threads=1)
samples=[ms.search_strategy.MeasureCandidate(tir.Schedule(m),ms.arg_info.ArgInfo.from_prim_func(m["main"])) for m in modules]
predictor=features.model(target,warmup=1)
predictor.load("study.npz")
np.testing.assert_array_equal(predictor.predict(ctx,samples),data["expected"])
assert unused()
"""
    p = subprocess.run(
        [sys.executable, "-c", command],
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        cwd=tmp_path,
        timeout=60,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr[-1300:]


def test_archive_corruption_cannot_replace_active_model(tmp_path):
    ctx, samples = option_cases(tmp_path)
    predictor = features.model(ctx.target, warmup=1)
    predictor.update(ctx, samples, [result(0.01), result(0.02)])
    expected = predictor.predict(ctx, samples)
    path = str(tmp_path / "stale.npz")
    predictor.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["features"][0, -1] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="checksum"):
        predictor.load(path)
    np.testing.assert_array_equal(expected, predictor.predict(ctx, samples))
