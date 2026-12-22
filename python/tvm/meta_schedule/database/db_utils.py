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

"""Resolve local MetaSchedule JSON pairs without modifying inputs or importing kernels."""

from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
from typing import NamedTuple

from tvm import meta_schedule as ms
from tvm.error import TVMError


EQUALITY_MODES = ("structural", "ignore-ndarray", "anchor-block")
_PAIR_NAME = re.compile(r"(?P<prefix>.*?)(?P<table>workload|tuning_record)(?P<plural>s?)\.json$")


def add_load_ms_db_args(parser):
    """Common flags for the legacy module entry points."""
    parser.add_argument("in_db", help="database directory, JSON file or local tar archive")
    parser.add_argument("--limit", type=int, help="maximum tuning records per input, zero for all")
    parser.add_argument("--module-equality", choices=EQUALITY_MODES, default="structural")


class DatabasePaths(NamedTuple):
    """The workload and tuning record tables belonging to a single database."""

    workload: Path
    tuning_record: Path

    @classmethod
    def from_file(cls, path):
        match = _PAIR_NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Expected a workload or tuning_record JSON filename, got {path}")
        return cls(
            *(
                path.with_name(match["prefix"] + table + match["plural"] + ".json")
                for table in ("workload", "tuning_record")
            )
        )

    @classmethod
    def in_directory(cls, directory):
        return cls.from_file(directory / "database_workload.json")


def _unique_pair(paths, source):
    candidates = {DatabasePaths.from_file(p) for p in paths if _PAIR_NAME.fullmatch(p.name)}
    if not candidates:
        raise ValueError(f"No MetaSchedule JSON pair in {source}")
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous database in {source}. Select one JSON pair explicitly.")
    pair = candidates.pop()
    for path in pair:
        if path not in paths:
            raise ValueError(f"Incomplete database in {source}. Missing {path}")
    return pair


def _archive_members(archive):
    """Inspect names first. Copy only the two regular tables into fixed local files."""
    members = {}
    for member in archive:
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
            raise ValueError(f"Unsafe archive member {member.name!r}")
        if member.isfile() and _PAIR_NAME.fullmatch(path.name):
            if path in members:
                raise ValueError(f"Ambiguous duplicate archive member {member.name!r}")
            members[path] = member
    return members


@contextmanager
def database_paths(source):
    """Yield a complete local pair. Temporary archive files live only within this scope."""
    path = Path(source)
    if path.is_dir():
        yield _unique_pair({p for p in path.rglob("*.json") if p.is_file()}, path)
    elif not path.is_file():
        raise ValueError(f"Database input does not exist or is not a regular file. Got {path}")
    elif path.suffix == ".json":
        pair = DatabasePaths.from_file(path)
        for table in pair:
            if not table.is_file():
                raise ValueError(f"Incomplete database. Missing {table}")
        yield pair
    else:
        with tempfile.TemporaryDirectory() as work:
            output = DatabasePaths.in_directory(Path(work))
            with tarfile.open(path, "r:*") as archive:
                members = _archive_members(archive)
                pair = _unique_pair(members, path)
                for table, destination in zip(pair, output):
                    with archive.extractfile(members[table]) as src, destination.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            yield output


def validate_options(module_equality, limit):
    if module_equality not in EQUALITY_MODES:
        raise ValueError(f"Unknown module equality {module_equality!r}")
    if limit is not None and (not isinstance(limit, int) or limit < 0):
        raise ValueError("The record limit must be a nonnegative integer.")


def _load(source, module_equality, limit, *, archive=False):
    validate_options(module_equality, limit)
    with database_paths(source) as paths:

        def open_native():
            return ms.database.JSONDatabase(
                *map(str, paths), allow_missing=False, module_equality=module_equality, limit=limit
            )

        try:
            db = open_native()
        except (ValueError, TVMError) as err:
            # The fast native path handles ordinary records. On replay failure,
            # identify the row and lazily prepare only requested intrinsics.
            from .records import read_records

            records = read_records(paths.workload, module_equality, limit)
            for record in records:
                record.replay()
            if not any(record.intrinsics for record in records):
                raise ValueError(f"Unable to load MetaSchedule database {source}. {err}") from err
            db = open_native()
        if archive:
            # Do not expose a JSONDatabase pointing into a deleted temporary directory.
            memory = ms.database.MemoryDatabase(module_equality=module_equality)
            db_to_json_db(db, memory)
            return memory
        return db


def load_ms_db_dir(in_db_dir, module_equality="structural", allow_empty=False, limit=None):
    """Load a single pair, even when nested below the supplied directory."""
    if not Path(in_db_dir).is_dir():
        raise ValueError(f"Expected a database directory. Got {in_db_dir}")
    db = _load(in_db_dir, module_equality, limit)
    if not allow_empty and not len(db):
        raise ValueError(f"Empty MetaSchedule database in {in_db_dir}")
    return db


def load_ms_db_file(in_db_file, module_equality="structural", limit=None):
    """Open either table of a named JSON pair."""
    if Path(in_db_file).suffix != ".json" or not Path(in_db_file).is_file():
        raise ValueError(f"Expected a database JSON file. Got {in_db_file}")
    return _load(in_db_file, module_equality, limit)


def load_ms_db_archive(in_db_archive, module_equality="structural", limit=None):
    """Return a memory database detached from the archive and temporary files."""
    return _load(in_db_archive, module_equality, limit, archive=True)


def load_ms_db_s3(in_db_url, module_equality="structural", limit=None):
    """Import the optional S3 adapter only for an explicit S3 URL."""
    from .s3_json_database import S3JSONDatabase

    if limit:
        raise NotImplementedError("S3 input does not support a record limit")
    return S3JSONDatabase(in_db_url, module_equality=module_equality)


def load_ms_db_wrapper(in_arg, module_equality="structural", limit=None):
    """Resolve an existing database object, a directory, a file or an archive."""
    validate_options(module_equality, limit)
    if isinstance(in_arg, ms.database.Database):
        if not limit:
            return in_arg
        dest = ms.database.MemoryDatabase(module_equality=module_equality)
        for record in list(in_arg.get_all_tuning_records())[:limit]:
            commit_record(dest, record)
        return dest
    if str(in_arg).startswith("s3://"):
        return load_ms_db_s3(in_arg, module_equality, limit)
    path = Path(in_arg)
    if path.is_dir():
        return load_ms_db_dir(path, module_equality, allow_empty=True, limit=limit)
    if path.suffix == ".json":
        return load_ms_db_file(path, module_equality, limit)
    return load_ms_db_archive(path, module_equality, limit)


def commit_record(destination, record):
    """Rebind a record to the destination's canonical workload and equality mode."""
    workload = destination.commit_workload(record.workload.mod)
    destination.commit_tuning_record(
        ms.database.TuningRecord(
            record.trace,
            workload,
            record.run_secs,
            record.target,
            record.args_info,
            record.timestamp,
            record.space_idx,
        )
    )


def db_to_json_db(db, json_db, append=False):
    """Copy tuning records into a compatible database without foreign workload handles."""
    if db.same_as(json_db):
        raise ValueError("Cannot copy a database into itself")
    if len(json_db) and not append:
        raise ValueError("Destination already contains records. Use append=True to extend it.")
    for record in db.get_all_tuning_records():
        commit_record(json_db, record)
