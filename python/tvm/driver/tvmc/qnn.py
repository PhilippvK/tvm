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
"""Shared, compilation-scoped QNN legalization options for Relay drivers."""

import argparse
from contextlib import nullcontext

import tvm

from . import TVMCException


DEFAULT_LEGALIZE_OPS = ("qnn.dense", "qnn.conv2d")
_CONFIG = "relay.qnn.disable_legalize_ops"


def _validated_ops(value):
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (tuple, list, tvm.ir.Array)) or not value:
        raise TVMCException("Expected a non-empty list of QNN operators.")
    known = set(tvm.ir.Op.list_op_names())
    names = []
    for item in value:
        name = str(item).strip()
        if not name.startswith("qnn.") or name not in known:
            raise TVMCException(f"Unknown QNN operator {name!r}")
        op = tvm.ir.Op.get(name)
        if op.get_attr("FTVMQnnLegalize") is None:
            raise TVMCException(f"{name} has no QNN legalization callback")
        if op.get_attr("FTVMQnnCanonicalize") is None:
            raise TVMCException(f"{name} requires legalization and has no QNN canonicalization")
        if name not in names:
            names.append(name)
    return tuple(names)


def _parse_legalize_ops(value):
    try:
        return _validated_ops(value)
    except TVMCException as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def add_legalize_args(parser):
    """Expose the same controls for compilation and tuning."""
    parser.add_argument(
        "--disable-legalize",
        action="store_true",
        help="skip target-specific QNN legalization for " + ", ".join(DEFAULT_LEGALIZE_OPS),
    )
    parser.add_argument(
        "--disable-legalize-ops",
        type=_parse_legalize_ops,
        help="skip legalization for this comma-separated list of QNN operators instead of the defaults",
    )


def configure_legalization(config, disable_legalize=False, ops=None, disabled_pass=None):
    """Resolve explicit choices first, then inherit the surrounding scope."""
    if ops is None and disable_legalize:
        ops = DEFAULT_LEGALIZE_OPS
    if ops is None:
        ops = config.get(_CONFIG, tvm.transform.PassContext.current().config.get(_CONFIG))
    if ops is not None:
        if disabled_pass and "QnnCanonicalize" in disabled_pass:
            raise TVMCException("Selective QNN legalization requires QnnCanonicalize.")
        config[_CONFIG] = list(_validated_ops(ops))


def OptionallyDisableLegalize(disable_legalize, ops=None):
    """Return a nested pass context without modifying process-wide operator attributes."""
    if not disable_legalize and ops is None:
        return nullcontext()
    current = tvm.transform.PassContext.current()
    config = dict(current.config)
    configure_legalization(config, disable_legalize, ops, current.disabled_pass)
    return tvm.transform.PassContext(
        opt_level=current.opt_level,
        required_pass=current.required_pass,
        disabled_pass=current.disabled_pass,
        instruments=current.instruments,
        config=config,
    )
