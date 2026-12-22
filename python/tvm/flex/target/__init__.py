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

"""Data-only CPU profiles, target resolution and execution policy."""

from .model import (
    EXTENSIONS,
    VERSION,
    Board,
    Core,
    CoreGroup,
    Extension,
    Family,
    ISA,
    Memory,
    Profile,
    Runtime,
    Toolchain,
    Vector,
)
from .profiles import load_profile, profile_names
from .binding import Resolution, resolve
from .execution import ExecutionPlan, plan_execution


def __getattr__(name):
    # Parsing profile data in a worker must not initialize the model analyzer.
    if name in ("Assessment", "Layer", "Recode", "assess", "exact_recode"):
        from . import legality

        return getattr(legality, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
