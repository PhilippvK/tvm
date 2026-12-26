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

"""Offline FLEX candidate comparison. No registration, compilation or database queries."""

from .model import (
    VERSION,
    Binding,
    Charge,
    ActivationLayout,
    ConvLayout,
    Features,
    Interface,
    KernelRef,
    Port,
    Region,
    Resources,
    Snapshot,
    Step,
    Study,
    Task,
    Trial,
    Variant,
)
from .records import Review, review
from .result import Assignment, Counts, Decision, Estimate, Result, Row, StepCost
from .selection import select
from .summary import format_summary
from .layouts import ConvGeometry, Conversion, conv_geometry, conv_layout, conversions
