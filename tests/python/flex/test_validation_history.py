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

"""A terminal observation and its native row have one owner through a process interruption."""

import pytest
from tvm import meta_schedule as ms
from tvm.meta_schedule.database.records import read_records
from tvm.flex.dispatch import validation as v
from validation_fixtures import study, samples


class PowerLoss(BaseException):
    pass


@pytest.mark.parametrize("after", [False, True])
def test_interrupt_between_prepare_native_row_and_completion(tmp_path, monkeypatch, after):
    from tvm.flex.dispatch.validation import journal

    spec = study(budget=3)
    path = tmp_path / "study"
    session = v.Session.create(spec, path)
    real = journal.publish

    def crash(*args, **kwargs):
        if after:
            real(*args, **kwargs)
        raise PowerLoss()

    with monkeypatch.context() as change:
        change.setattr(journal, "publish", crash)
        with pytest.raises(PowerLoss):
            session.step(samples())
    assert len(read_records(path)) == int(after)
    restarted = v.Session.resume(study(budget=3), path)
    (first,) = restarted.ledger.attempts
    assert first.status == "completed"
    assert restarted.report().progress.remaining == 2
    assert len(read_records(path)) == 1
    before = {f.name: f.read_bytes() for f in path.glob("*.json")}
    again = v.Session.resume(spec, path)
    assert again.ledger == restarted.ledger
    assert before == {f.name: f.read_bytes() for f in path.glob("*.json")}
    # An intentional repeat can have exactly the same samples.
    other = again.step(samples(), repeat=first.id)
    assert other.number == 2 and other.id != first.id and other.status == "completed"
    assert again.report().progress.repeated == 1
    assert len(read_records(path)) == 2
    assert len(ms.database.JSONDatabase(work_dir=str(path))) == 2


def test_recovery_rejects_foreign_or_duplicate_history_and_ledger(tmp_path):
    spec = study()
    path = tmp_path / "study"
    session = v.Session.create(spec, path)
    session.step(samples())
    f = path / "database_tuning_record.json"
    initial = f.read_bytes()
    with pytest.raises(ValueError, match="contract|study|plan"):
        v.Session.resume(study(offset=2), path)
    with pytest.raises(ValueError, match="contract|study|plan"):
        v.Session.resume(study(budget=3), path)
    with pytest.raises(ValueError, match="exists"):
        v.Session.create(spec, path)
    for corrupt in (initial + initial, b"", b"incomplete"):
        f.write_bytes(corrupt)
        with pytest.raises(ValueError, match="record|native|history|JSON|json"):
            v.Session.resume(spec, path)
        assert f.read_bytes() == corrupt
    f.write_bytes(initial)
    assert v.Session.resume(spec, path).report() == session.report()


def test_stale_session_cannot_spend_another_submitter_slot(tmp_path):
    spec = study()
    path = tmp_path / "study"
    first = v.Session.create(spec, path)
    stale = v.Session.resume(spec, path)
    first.step(samples())
    with pytest.raises(ValueError, match="stale"):
        stale.step(samples())
    assert len(read_records(path)) == 1
    assert len(v.Session.resume(spec, path).ledger.attempts) == 1


@pytest.mark.parametrize("built", [False, True])
def test_interrupt_before_verified_observation_is_not_retried(tmp_path, monkeypatch, built):
    from tvm.flex.dispatch.validation import adapter

    session = v.Session.create(study(), tmp_path / "study")

    def crash(folder, study, active, simulation, checkpoint):
        if built:
            checkpoint()
        raise PowerLoss()

    monkeypatch.setattr(adapter, "execute", crash)
    with pytest.raises(PowerLoss):
        session.step(samples())
    recovered = v.Session.resume(study(), session.folder)
    (attempt,) = recovered.ledger.attempts
    assert attempt.status == "failed" and attempt.built == built
    assert attempt.reasons == (("interrupted_run" if built else "interrupted_build"),)
    assert recovered.report().progress.submitted == 1 and not read_records(session.folder)


def test_second_writer_is_refused(tmp_path):
    from tvm.flex.dispatch.validation import journal

    session = v.Session.create(study(), tmp_path / "study")
    with journal.locked(session.folder):
        with pytest.raises(ValueError, match="writer"):
            session.step(samples())
    assert not session.ledger.attempts


def test_native_row_with_same_prefix_but_different_evidence_is_never_repaired(
    tmp_path, monkeypatch
):
    from tvm.flex.dispatch.validation import journal

    path = tmp_path / "study"
    session = v.Session.create(study(), path)
    real = journal.publish

    def crash(path, row):
        row[1][1] = [0.01, 0.02]
        real(path, row)
        raise PowerLoss()

    monkeypatch.setattr(journal, "publish", crash)
    with pytest.raises(PowerLoss):
        session.step(samples())
    before = (path / "database_tuning_record.json").read_bytes()
    with pytest.raises(ValueError, match="another result"):
        v.Session.resume(study(), path)
    assert (path / "database_tuning_record.json").read_bytes() == before


def test_invalid_pending_evidence_cannot_be_published(tmp_path, monkeypatch):
    from dataclasses import replace
    from tvm.flex.dispatch.validation import journal

    spec = study(budget=1)
    path = tmp_path / "study"
    session = v.Session.create(spec, path)

    def crash(*args):
        raise PowerLoss()

    with monkeypatch.context() as m:
        m.setattr(journal, "publish", crash)
        with pytest.raises(PowerLoss):
            session.step(samples())
    saved = journal.load(path)
    evidence = saved.pending
    for damaged in (
        replace(evidence, polls=spec.contract.protocol.max_polls + 1),
        replace(evidence, imports=(v.Import("fake", "fake", 1, "fake", "fake", "fake"),)),
    ):
        journal.save(path, replace(saved, pending=damaged))
        with pytest.raises(ValueError, match="poll|imports"):
            v.Session.resume(spec, path)
        assert not read_records(path)
    journal.save(path, saved)
    session = v.Session.resume(spec, path)
    assert session.ledger.attempts[0].status == "completed"
    state = journal.load(path)
    journal.save(path, replace(state, outcomes=(replace(evidence, polls=0),)))
    with pytest.raises(ValueError, match="poll"):
        v.Session.open_completed(spec, path)
