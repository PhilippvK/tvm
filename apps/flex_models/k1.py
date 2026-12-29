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

"""Activate the trusted K1 example library for a saved data-only profile.

This application owns the implementations. No file named by the profile is
imported as Python. Activation binds descriptors without building objects,
choosing workloads, registering TensorIntrins or opening a device.
"""
from dataclasses import replace

from tvm.flex.target import load_profile

from . import updates, x60


def _panel(entry):
    op = entry.instruction.op
    if entry.object_sha256:
        spec = x60.ImportedPanel(
            entry.family,
            op.m,
            op.n,
            op.k,
            entry.options.unroll,
            entry.native.symbol,
            entry.object_sha256,
        )
    else:
        spec = x60.Panel(entry.family, op.m, op.n, entry.options.unroll)
    return x60.kernel(spec, entry.options.row_group)


def install(reference):
    """Verify and bind the K1 entries from a profile object or local JSON path.

    Use a catalog containing just the example library. Additional trusted
    assets need their own installer. Aliases and priorities may be changed.
    Imported object bytes still have to be supplied by the deployment.
    """
    board = load_profile(reference)
    if (
        board.version != 2
        or not board.catalog.entries
        or board.catalog.transforms
        or board.catalog.residuals
    ):
        raise ValueError("expected a K1 native kernel catalog")
    fixed = None
    for entry in board.catalog.entries:
        if not entry.native:
            raise ValueError(f"{entry.id}: not a native K1 contract")
        if entry.is_panel:
            declarations = (_panel(entry),)
        else:
            if fixed is None:
                fixed = updates.catalog().entries
            declarations = fixed
        if not any(replace(k, id=entry.id, priority=entry.priority) == entry for k in declarations):
            raise ValueError(f"{entry.id}: mismatched K1 library contract")
    return board
