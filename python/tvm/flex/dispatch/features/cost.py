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

"""Offline XGBoost adapter with checked, pickle-free restart files."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import tvm
from tvm.flex.target import resolve
from tvm.meta_schedule.cost_model import PyCostModel, XGBModel
from tvm.meta_schedule.cost_model.xgb_model import FeatureGroup, XGBConfig
from tvm.meta_schedule.utils import derived_object

from ..model import _Document, VERSION, _required
from .extractor import extractor
from .schema import Schema


@dataclass(frozen=True)
class ModelSpec(_Document):
    """Model compatibility includes the full native prefix, feature order and deployment."""

    schema: Schema
    target: str
    protocol: str
    compiler: str
    xgboost: str
    seed: int
    warmup: int
    early_stopping: int
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "target", "protocol", "compiler", "xgboost")
        if not 0 <= self.seed < 2 ** 31 or self.warmup < 0 or self.early_stopping < 1:
            raise ValueError("invalid seed, warmup or early stopping rounds")


def _checksum(arrays):
    digest = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        digest.update(repr((key, value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _arrays(native, spec):
    samples = [
        (g.group_hash, x, c)
        for g in native.data.values()
        for x, c in zip(g.features, g.costs, strict=True)
    ]
    payload = b""
    if native.booster is not None:
        try:
            payload = native.booster.save_raw(raw_format="json")
        except TypeError:
            payload = native.booster.save_raw()
    return dict(
        metadata=np.array(spec.to_json()),
        groups=np.array([key for key, _, _ in samples], dtype=str),
        rows=np.array([len(x) for _, x, _ in samples], dtype="int64"),
        costs=np.array([cost for _, _, cost in samples], dtype="float32"),
        features=np.concatenate([x for _, x, _ in samples])
        if samples
        else np.empty((0, spec.schema.width), "float32"),
        booster=np.frombuffer(payload, dtype="uint8"),
    )


def _read(path, spec):
    import xgboost as xgb

    with np.load(path, allow_pickle=False) as archive:
        fields = {"metadata", "groups", "rows", "costs", "features", "booster", "checksum"}
        if set(archive.files) != fields or len(archive.files) != len(fields):
            raise ValueError("incompatible model archive")
        if ModelSpec.from_json(str(archive["metadata"])) != spec:
            raise ValueError("incompatible deployment or feature schema")
        arrays = {key: archive[key] for key in fields - {"checksum"}}
        if _checksum(arrays) != str(archive["checksum"]):
            raise ValueError("model archive checksum mismatch")
    keys, rows, costs, xs, payload = (
        arrays[k] for k in ("groups", "rows", "costs", "features", "booster")
    )
    if (
        rows.ndim != 1
        or rows.dtype != "int64"
        or (rows <= 0).any()
        or keys.shape != rows.shape
        or keys.dtype.kind != "U"
        or costs.shape != rows.shape
        or costs.dtype != "float32"
        or not np.isfinite(costs).all()
        or (costs <= 0).any()
        or xs.dtype != "float32"
        or xs.shape != (sum(map(int, rows)), spec.schema.width)
        or not np.isfinite(xs).all()
        or payload.ndim != 1
        or payload.dtype != "uint8"
        or bool(payload.size) != bool(len(rows))
    ):
        raise ValueError("invalid model matrix or missing booster")
    booster = None
    if len(payload):
        booster = xgb.Booster(params={"nthread": 1})
        booster.load_model(bytearray(payload))
        if booster.num_features() != spec.schema.width:
            raise ValueError("incompatible XGBoost input width")
    # Native updates append whole batches. Reconstruct each group once, avoiding
    # a new NumPy allocation per row when restoring a long history.
    grouped = OrderedDict()
    offset = 0
    for key, length, cost in zip(keys.tolist(), rows.tolist(), costs):
        samples, labels = grouped.setdefault(key, ([], []))
        samples.append(xs[offset : offset + length])
        labels.append(cost)
        offset += length
    data = OrderedDict(
        (key, FeatureGroup(key, samples, np.asarray(labels, dtype="float32")))
        for key, (samples, labels) in grouped.items()
    )
    return data, len(rows), booster


@derived_object
class _Model(PyCostModel):
    def __init__(self, target, mode, seed, warmup, protocol, early_stopping):
        import xgboost as xgb

        ext = extractor(mode)
        self.spec = ModelSpec(
            ext.schema,
            resolve(target).digest,
            protocol,
            str(tvm.support.libinfo()["GIT_COMMIT_HASH"]),
            xgb.__version__,
            seed,
            warmup,
            early_stopping,
        )
        self.native = XGBModel(
            extractor=ext,
            config=XGBConfig(nthread=1, seed=seed, tree_method="hist"),
            num_warmup_samples=warmup,
            early_stopping_rounds=early_stopping,
            verbose_eval=0,
            adaptive_training=False,
        )

    def _check(self, context):
        if resolve(context.target).digest != self.spec.target:
            raise ValueError("incompatible model deployment")
        if self.native.extractor.schema != self.spec.schema:
            raise ValueError("incompatible extractor")

    def update(self, context, candidates, results):
        self._check(context)
        if len(results) != len(candidates):
            raise ValueError("one result required per candidate")
        for result in results:
            if result.error_msg or not result.run_secs:
                raise ValueError("use only successful, verified results")
            values = np.asarray([float(x) for x in result.run_secs], dtype="float32")
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError("expected finite positive run times")
        self.native.update(context, candidates, results)

    def predict(self, context, candidates):
        self._check(context)
        # Match the stock cold-start distribution without disturbing the global RNG.
        # Missing packs keep their cold score. Never pass an empty pack to PackSum.
        scores = np.random.default_rng(self.spec.seed).random(len(candidates))
        if (
            candidates
            and self.native.data_size >= self.spec.warmup
            and self.native.booster is not None
        ):
            rows = self.native.extractor.extract_from(context, candidates)
            live = [i for i, x in enumerate(rows) if x.shape[0]]
            if live:
                scores[live] = self.native._predict(
                    [rows[i].numpy().astype("float32") for i in live]
                )
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite model prediction")
        return scores

    def save(self, path):
        arrays = _arrays(self.native, self.spec)
        with NamedTemporaryFile(dir=Path(path).parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.savez_compressed(stream, **arrays, checksum=np.array(_checksum(arrays)))
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    def load(self, path):
        data, size, booster = _read(path, self.spec)
        self.native.data = data
        self.native.data_size = size
        self.native.last_train_size = size
        self.native.booster = booster


def model(target, mode="kernel", *, seed=43, warmup=100, protocol="offline-v1", early_stopping=5):
    """Use one compatible deployment per model. The caller supplies verified examples."""
    return _Model(target, mode, seed, warmup, protocol, early_stopping)
