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

"""Test-only installation of the external example library."""
from pathlib import Path
import sys

APPS = Path(__file__).resolve().parents[3] / "apps"
sys.path.insert(0, str(APPS))
try:
    from flex_models import ime1, pie, pie_tile, updates, x60
finally:
    sys.path.pop(0)


def proposed(report, *, workers=1, scratch_bytes=0, hardware_limit=None, **controls):
    """Apply the historical experiment limits to an external catalog."""
    from tvm.flex.dispatch import compiler as fc

    profile = pie.templates(workers=workers, hardware_limit=hardware_limit)
    policy = fc.CRTPolicy(
        launches=(0, 2) if workers == 2 else (0,),
        allow_hardware=hardware_limit is not None,
        minimum_trips=4,
        scalar_alignment=16,
        pack_controls=True,
        channel_factors=(1, 2),
        position_factors=(1, 2, 8),
        **controls,
    )
    return fc.crt_design(report, profile, scratch_bytes=scratch_bytes, policy=policy)


def sweep(
    report,
    *,
    workers=1,
    scratch_bytes=0,
    hardware_limit=None,
    direct_qnn=False,
    packed_controls=False,
    qacc=False,
    qacc_reduction="update",
):
    """Request the broad historical test matrix from the common planner."""
    from types import SimpleNamespace
    from tvm.flex.dispatch import compiler as fc

    profile = pie.templates(
        workers=workers,
        hardware_limit=hardware_limit,
        sweep=True,
        broadcast=qacc,
        reduction=qacc_reduction,
    )
    policy = fc.CRTPolicy(
        launches=(0, 1, 2),
        scalar_alignment=16,
        paths="all",
        direct_qnn=direct_qnn,
        fused=False,
        transforms=False,
        pack_controls=packed_controls,
        allow_hardware=hardware_limit is not None,
        residuals=False,
    )
    menu = fc.crt_design(report, profile, scratch_bytes=scratch_bytes, policy=policy)
    return SimpleNamespace(
        profile=menu.profile,
        resources=menu.resources,
        points=menu.points,
        per_call={k: tuple(p.impl for p in v) for k, v in menu.per_call.items()},
    )


def with_updates(target):
    """Freeze the independently supplied fixed-update library into a target."""
    from tempfile import TemporaryDirectory
    from tvm.target import Target

    with TemporaryDirectory() as directory:
        path = Path(directory) / "updates.json"
        base = target.split("-profile=", 1)[1].split()[0]
        path.write_text(updates.profile(base).to_json())
        return Target(target.replace("-profile=" + base, "-profile=" + str(path)))
