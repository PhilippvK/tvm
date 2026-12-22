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

"""Inspect serialized MetaSchedule records without running their schedule programs.

Keep workload equality in TVM. Preserve the original trace, target, argument
metadata and optional trailing fields until an operation explicitly needs replay.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import islice
import json
import math
import os
import shutil
from pathlib import Path
import tarfile
import tempfile

import tvm
from tvm import meta_schedule as ms

from .db_utils import DatabasePaths, database_paths, validate_options


def _json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, eq=False)
class Record:
    """A record with the workload handle from a shared TVM equality context."""

    workload: ms.database.Workload
    payload: list
    location: str

    def __post_init__(self):
        raw = self.payload
        if not isinstance(raw, list) or not 4 <= len(raw) <= 6:
            raise ValueError("expected four to six tuning record fields")
        if (
            not isinstance(raw[0], list)
            or len(raw[0]) != 2
            or not all(isinstance(part, list) for part in raw[0])
        ):
            raise ValueError("expected trace instructions and decisions")
        for inst in self.instructions:
            if (
                not isinstance(inst, list)
                or len(inst) != 4
                or not isinstance(inst[0], str)
                or not all(isinstance(x, list) for x in inst[1:])
            ):
                raise ValueError("invalid trace instruction")
            if inst[0] == "Tensorize" and (not inst[2] or not isinstance(inst[2][0], str)):
                raise ValueError("invalid Tensorize intrinsic")
        if raw[1] is not None and (
            not isinstance(raw[1], list)
            or any(not _number(sample) or sample < 0 for sample in raw[1])
        ):
            raise ValueError("expected finite nonnegative run times in seconds")
        if raw[2] is not None and (
            not isinstance(raw[2], dict) or not isinstance(raw[2].get("kind"), str)
        ):
            raise ValueError("expected an exported target with a kind")
        if raw[3] is not None and not isinstance(raw[3], list):
            raise ValueError("invalid argument metadata")
        if self.timestamp is not None and not _number(self.timestamp):
            raise ValueError("invalid timestamp")
        if len(raw) == 6 and raw[5] is not None and not isinstance(raw[5], int):
            raise ValueError("invalid search space index")

    @property
    def trace(self):
        return self.payload[0]

    @property
    def instructions(self):
        return self.trace[0]

    @property
    def intrinsics(self):
        return [attrs[0] for kind, _, attrs, _ in self.instructions if kind == "Tensorize"]

    @property
    def run_secs(self):
        return self.payload[1] or []

    @property
    def timestamp(self):
        return self.payload[4] if len(self.payload) > 4 else None

    @cached_property
    def target(self):
        return tvm.target.Target(self.payload[2]) if self.payload[2] is not None else None

    @cached_property
    def key(self):
        # Target strings may omit attributes. Compare the full exported target.
        return (self.workload, _json(self.payload[2]))

    @property
    def identity(self):
        return (self.workload, _json(self.payload))

    @cached_property
    def valid_measurements(self):
        """Match the native trace policy and exclude failed measurements."""
        insts = self.instructions
        if not insts or (insts[0][0] == "EnterPostproc" and len(insts) > 1):
            return 0
        return sum(sample != 1e10 for sample in self.run_secs)

    @cached_property
    def mean(self):
        """Native ranking includes sentinel penalties for partially failed runs."""
        if not self.valid_measurements:
            return None
        return sum(self.run_secs) / len(self.run_secs)

    def replay(self):
        """Reconstruct a native record, identifying the affected row on error."""
        try:
            for name in self.intrinsics:
                _ensure_intrinsic(name, self.target)
            return ms.database.TuningRecord.from_json(self.payload, self.workload)
        except (ValueError, TypeError, RuntimeError, tvm.error.TVMError) as err:
            raise ValueError(f"{self.location} cannot replay. {err}") from err


def _ensure_intrinsic(name, target):
    if tvm.tir.TensorIntrin.get(name, allow_missing=True) is not None:
        return
    # Built-in registration is needed only for a concrete Tensorize request.
    from tvm.tir import tensor_intrin

    if tvm.tir.TensorIntrin.get(name, allow_missing=True) is not None:
        return
    if (
        name.startswith("rvv_dot_")
        and target is not None
        and str(target.attrs.get("mtriple", "")).startswith("riscv")
    ):
        tensor_intrin.riscv_cpu.register_rvv_isa_intrinsics(target)
        if tvm.tir.TensorIntrin.get(name, allow_missing=True) is not None:
            return
    raise ValueError(f"Tensor intrinsic {name!r} is unavailable. Register it before replay.")


def _load_workloads(path, pool):
    workloads = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            try:
                entry = json.loads(line)
                if (
                    not isinstance(entry, list)
                    or len(entry) != 2
                    or not all(isinstance(x, str) for x in entry)
                ):
                    raise ValueError("expected a workload hash and serialized module")
                mod = ms.database.Workload.from_json(entry).mod
                workloads.append(pool.commit_workload(mod))
            except (TypeError, ValueError, tvm.error.TVMError) as err:
                raise ValueError(f"{path.name} workload {index}. {err}") from err
    return workloads


def read_records(source, module_equality="structural", limit=None, *, pool=None):
    """Read in file order. Reuse a pool across inputs to canonicalize workloads."""
    validate_options(module_equality, limit)
    if pool is None:
        pool = ms.database.MemoryDatabase(module_equality=module_equality)
    if isinstance(source, ms.database.Database) or str(source).startswith("s3://"):
        from .db_utils import load_ms_db_wrapper

        native = load_ms_db_wrapper(source, module_equality)
        return [
            Record(pool.commit_workload(r.workload.mod), r.as_json(), f"record {i}")
            for i, r in enumerate(islice(native.get_all_tuning_records(), limit or None), 1)
        ]
    records = []
    with database_paths(source) as paths:
        workloads = _load_workloads(paths.workload, pool)
        with paths.tuning_record.open(encoding="utf-8") as stream:
            for index, line in enumerate(islice(stream, limit or None), 1):
                location = f"{source} record {index}"
                try:
                    row = json.loads(line)
                    if (
                        not isinstance(row, list)
                        or len(row) != 2
                        or type(row[0]) is not int
                        or not 0 <= row[0] < len(workloads)
                    ):
                        raise ValueError("expected an existing workload index and a tuning record")
                    records.append(Record(workloads[row[0]], row[1], location))
                except (TypeError, ValueError) as err:
                    raise ValueError(f"{location}. {err}") from err
    return records


def as_database(records, module_equality="structural"):
    """Build a native memory database after complete, explicit trace replay."""
    out = ms.database.MemoryDatabase(module_equality=module_equality)
    for record in records:
        workload = out.commit_workload(record.workload.mod)
        out.commit_tuning_record(Record(workload, record.payload, record.location).replay())
    return out


_ARCHIVES = {".tar": "w", ".tar.xz": "w:xz", ".xz": "w:xz"}


def protect_output(path, inputs):
    """Refuse both table aliases and destinations inside an input directory."""
    if path.is_symlink():
        raise ValueError(f"Refusing a symbolic link destination {path}")
    for source in inputs:
        if isinstance(source, ms.database.Database):
            tables = [
                getattr(source, name, None) for name in ("path_workload", "path_tuning_record")
            ]
            locations = [Path(p) for p in tables if p]
        else:
            src = Path(source)
            locations = (
                DatabasePaths.from_file(src) if src.is_file() and src.suffix == ".json" else [src]
            )
        for item in locations:
            if (
                path.resolve() == item.resolve()
                or item.is_dir()
                and item.resolve() in path.resolve().parents
                or path.exists()
                and item.exists()
                and path.samefile(item)
            ):
                raise ValueError(f"Output {path} overlaps input {item}")


def _write_tables(records, pair, module_equality, existing):
    pool = ms.database.MemoryDatabase(module_equality=module_equality)
    indices = {}
    if existing:
        workloads = _load_workloads(existing.workload, pool)
        indices = {workload: i for i, workload in enumerate(workloads)}
        if len(indices) != len(workloads):
            raise ValueError(
                "Cannot append. Existing workload indices conflict under this module equality."
            )
        # Validate all existing rows before touching the destination.
        read_records(existing.workload, module_equality, pool=pool)
        for old, new in zip(existing, pair):
            shutil.copyfile(old, new)
            if new.stat().st_size:
                with new.open("rb+") as f:
                    f.seek(-1, 2)
                    if f.read(1) != b"\n":
                        f.write(b"\n")
    with pair.workload.open("a", encoding="utf-8") as workloads, pair.tuning_record.open(
        "a", encoding="utf-8"
    ) as rows:
        remap = {}
        for record in records:
            if record.workload not in remap:
                canonical = pool.commit_workload(record.workload.mod)
                if canonical not in indices:
                    indices[canonical] = len(indices)
                    workloads.write(_json(canonical.as_json()) + "\n")
                remap[record.workload] = indices[canonical]
            rows.write(_json([remap[record.workload], record.payload]) + "\n")


def _publish_pair(staged, output, existing, scratch):
    """Roll back the first table if publishing the second one fails."""
    published = []
    try:
        for new, dest in zip(staged, output):
            if existing:
                backup = scratch / dest.name
                # Preserve the old inode until both replacements have succeeded.
                os.link(dest, backup)
                new.replace(dest)
            else:
                os.link(new, dest)
            published.append(dest)
    except OSError:
        for dest in published:
            if existing:
                (scratch / dest.name).replace(dest)
            else:
                dest.unlink()
        raise


def write_records(records, destination, *, inputs, append=False, module_equality="structural"):
    """Stage a complete local result, preserving input data and unrelated files."""
    validate_options(module_equality, None)
    if destination is None or str(destination).startswith("s3://"):
        raise ValueError("An explicit local output is required.")
    path = Path(destination)
    protect_output(path, inputs)
    mode = next((v for suffix, v in _ARCHIVES.items() if path.name.endswith(suffix)), None)
    directory = mode is None and path.suffix != ".json"
    existing = None
    if mode:
        if append:
            raise ValueError("Cannot append to an archive. Use a new destination.")
        if path.exists():
            raise ValueError(f"Output already exists at {path}")
    else:
        if directory and path.exists() and not path.is_dir():
            raise ValueError(f"Output file already exists at {path}")
        output = DatabasePaths.in_directory(path) if directory else DatabasePaths.from_file(path)
        for table in output:
            protect_output(table, inputs)
        if directory and path.is_dir() and set(path.iterdir()).difference(output):
            raise ValueError(f"Output directory already exists with unrelated entries at {path}")
        if any(p.exists() for p in output):
            if not append:
                raise ValueError(
                    f"Output database already exists at {path}. Use --append to extend it."
                )
            if not all(p.is_file() for p in output):
                raise ValueError(f"Cannot append to an incomplete database at {path}")
            existing = output
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "db"
        stage.mkdir()
        tables = DatabasePaths.in_directory(stage)
        _write_tables(records, tables, module_equality, existing)
        if mode:
            with tarfile.open(scratch / "packed", mode) as archive:
                for source in tables:
                    info = tarfile.TarInfo(source.name)
                    info.size = source.stat().st_size
                    with source.open("rb") as stream:
                        archive.addfile(info, stream)
            os.link(scratch / "packed", path)
        elif directory and not path.exists():
            stage.rename(path)
        else:
            _publish_pair(tables, output, existing, scratch)


def publish(records, destination, *, inputs, count, module_equality, append):
    """Write a selected result and report counts for this operation only."""
    from .db_utils import db_to_json_db

    if isinstance(destination, ms.database.Database):
        if any(
            isinstance(source, ms.database.Database) and source.same_as(destination)
            for source in inputs
        ):
            raise ValueError("Output database overlaps input")
        db_to_json_db(as_database(records, module_equality), destination, append=append)
    else:
        write_records(
            records, destination, inputs=inputs, module_equality=module_equality, append=append
        )
    return dict(
        input=count, retained=len(records), rejected=count - len(records), written=len(records)
    )
