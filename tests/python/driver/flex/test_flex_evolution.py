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

"""CLI negotiation for ordinary LLVM search inside a FLEX study."""

from tvm import meta_schedule as ms
from tvm.driver.flex.main import _main
from tvm.flex.dispatch import tuning
from test_flex_planning import HOST, fixture


def test_lazy_llvm_plan_and_resume(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("started an optimizer while planning")

    monkeypatch.setattr(ms.cost_model, "XGBModel", forbidden)
    path, _, _, space = fixture(tmp_path)
    plan, second = tmp_path / "plan", tmp_path / "read"
    base = ["tune", "--flex-plan-only", "--target", HOST, str(path)]
    assert not _main(
        base
        + [
            "--flex-evolutionary",
            "--flex-space",
            str(space),
            "--trials",
            "220",
            "--flex-seed",
            "71",
            "-o",
            str(plan),
        ]
    )
    report = tuning.Report.from_json((plan / "flex-report.json").read_text())
    assert len(report.plan.search.streams) == 2
    assert report.plan.manifest.config.rules == ("serial", "llvm")
    assert report.progress.remaining == 220
    assert not _main(base + ["--flex-resume", str(plan), "-o", str(second)])
    for name in ("flex-report.json", "flex-summary.txt"):
        assert (plan / name).read_bytes() == (second / name).read_bytes()
    assert _main(base + ["--flex-resume", str(plan), "--flex-seed", "72"]) == 4
    assert "stale" in capsys.readouterr().err


def test_native_switch_requires_flex_study(tmp_path, capsys):
    path, _, _, _ = fixture(tmp_path)
    assert _main(["tune", "--target", HOST, "--flex-evolutionary", str(path)]) == 4
    assert "requires --flex-live or --flex-plan-only" in capsys.readouterr().err
