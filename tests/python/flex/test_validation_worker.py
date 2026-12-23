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

"""Interrupt a real child after durable publication, then replay twice in fresh processes."""

import os
from pathlib import Path
import subprocess
import sys

from tvm.flex.dispatch import validation as v
from tvm.flex.dispatch.validation import journal
from tvm.meta_schedule.database.records import read_records
from validation_fixtures import study, samples


def _worker(directory, stage):
    path = directory / "study"
    spec = study(budget=1)
    if stage == "interrupt":
        session = v.Session.create(spec, path)
        publish = journal.publish

        def crash(*args):
            publish(*args)
            os._exit(37)

        journal.publish = crash
        session.step(samples(3))
        raise AssertionError("did not interrupt a native write")
    session = v.Session.resume(spec, path)
    assert session.report().progress.remaining == 0
    assert len(session.ledger.attempts) == len(session.outcomes) == len(read_records(path)) == 1
    proof = directory / "proof.json"
    report = directory / "report.json"
    if stage == "recover":
        proof.write_text(session.verify().to_json())
        report.write_text(session.report().to_json())
    else:
        expected = v.Verification.from_json(proof.read_text())
        assert session.verify(expected=expected) == expected
        assert session.report().to_json() == report.read_text()


def test_process_death_after_native_commit_and_clean_replay(tmp_path):
    folder = tmp_path / "study"
    for stage, status in (("interrupt", 37), ("recover", 0), ("replay", 0)):
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(tmp_path), stage],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=120,
            check=False,
        )
        assert proc.returncode == status, proc.stderr[-1600:]
        records = (folder / journal.RECORDS).read_bytes()
        if stage == "interrupt":
            assert journal.load(folder).pending and len(read_records(folder)) == 1
            original = records
        else:
            assert records == original and journal.load(folder).pending is None
            files = {f.name: f.read_bytes() for f in folder.iterdir()}
            if stage == "recover":
                recovered = files
            else:
                assert recovered == files


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2])
