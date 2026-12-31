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

"""Opt-in Relay extraction and strict MetaSchedule replay for FLEX CPU targets."""

from .extraction import Extraction, Link, extract
from .history import Observation, Selection, observe, select
from .build import build, build_default, build_trivial, build_panel_candidate
from .panel_search import PanelSchedule, panel_context
from .kernel import kernel_trace
from .fusion import fused_trace
from .choices import Alternative, Group, Implementation
from .crt import CRTContraction, build_crt_candidate
from .crt_design import CRTPolicy, CRTDesign, CRTProposal, crt_design
from .crt_schedule import CRTSchedule, CRTSpace, crt_space
from .residual import CRTResidual, ResidualArithmetic, ResidualReceipt, crt_residual_menu
from .residual_space import ResidualSchedule, ResidualSpace, crt_residual_space
from .source import SourceMap
from .audit import Invocation, Manifest, PatchEpilogue
from .parallel import CPUDeployment, run_grouped
from .patch_panel import PatchPanel, build_spatial_candidate
from .epilogue import PatchEpilogueOffer
from .spatial import Im2Col, SpatialBinding, spatial_binding, im2col_trace, im2col_space
from .affinity import UNBOUND, Transition, observe_transition
from .graph import GraphSelection, select_graph
from .auto_dense import dense_context, build_dense_candidate
from .convolution import (
    ConvolutionSpace,
    ConvolutionSchedule,
    convolution_spaces,
    build_convolution_candidate,
)
