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

"""Check the admission boundary without starting a native predictor or worker."""

from collections import defaultdict
from dataclasses import replace

import pytest

from tvm.flex.dispatch.model import _digest
from tvm.flex.dispatch.tuning import adaptive
from tvm.flex.dispatch.tuning.evolution import Batch, Draw

from test_tuning_evolution import mixed


def first_wave(base):
    """Offer the existing serial program once per stream and reject a foreign trace."""
    batches = []
    for s in base.plan.search.streams:
        finite = next(p for p in base.plan.candidates if p.task == s.task)
        draws = (
            Draw(finite.digest, finite.trace),
            Draw("invalid", "invalid", "unapproved trace"),
        )
        batches.append(Batch(s.task, 0, False, _digest("llvm.feedback", ()), draws))
    plan, accepted = adaptive._extend(base.plan, tuple(batches), defaultdict(list))
    assert not accepted
    return adaptive._bind(base, plan, dict(base.candidates))


def test_uncharged_generation_and_paid_admission():
    base = mixed()
    with pytest.raises(ValueError, match="admission"):
        base.submit(base.start())
    planner = first_wave(base)
    report = planner.report()
    assert report.progress.submitted == 0
    assert not report.winning_trials
    assert report.progress.eligible == 6
    assert report.progress.duplicates == report.progress.rejected == 2
    for b in report.search_view.branches:
        if b.strategy == "llvm":
            assert (b.generated, b.duplicates, b.rejected, b.admitted, b.submitted) == (
                2,
                1,
                1,
                0,
                0,
            )
    ledger = planner.fail(planner.submit(planner.start()), "interrupted")
    assert ledger.attempts[0].number == 1
    with pytest.raises(ValueError, match="repeat"):
        planner.submit(ledger, repeat=ledger.attempts[0].id)
    pending = planner.report(ledger)
    assert pending.progress.remaining == base.plan.budget - 1
    assert pending.search_view.last_trial.wall_us is None
    assert pending.search_view.last_trial.marginal_us is None
    valid = adaptive.project(base, pending)
    assert valid.resume(pending) == ledger
    # A paid ID cannot be replayed as if it belongs to a different position.
    altered = replace(ledger.attempts[0], candidate=planner.plan.candidates[1].id)
    with pytest.raises(ValueError, match="order|ordinal"):
        adaptive.project(base, replace(pending, ledger=replace(ledger, attempts=(altered,))))


def test_stream_and_feedback_integrity():
    base = mixed()
    plan = first_wave(base).plan
    search = plan.search
    a, b = search.rounds[0]
    with pytest.raises(ValueError, match="stream"):
        replace(search, rounds=((b, a),))
    with pytest.raises(ValueError, match="warmup|phase"):
        replace(search, rounds=((replace(a, learned=True), b),))
    terminal = (replace(a, draws=()), replace(b, draws=()))
    with pytest.raises(ValueError, match="exhausted"):
        replace(search, rounds=(terminal, (a, b)))
    with pytest.raises(ValueError, match="stale"):
        adaptive._extend(base.plan, (replace(a, feedback="wrong"), b), defaultdict(list))
    with pytest.raises(ValueError, match="stale"):
        adaptive._extend(base.plan, (replace(a, trained=1), b), defaultdict(list))
    with pytest.raises(ValueError, match="stream"):
        replace(search, streams=(search.streams[0],) * 2, rounds=())
    with pytest.raises(ValueError, match="LLVM"):
        replace(base.plan, candidates=(replace(base.plan.candidates[0], rule="llvm"),))
