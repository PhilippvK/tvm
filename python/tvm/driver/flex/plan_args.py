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

"""Offline driver options. Import the compiler and feature code only on demand."""


def _common(parser):
    group = parser.add_argument_group("FLEX offline studies")
    group.add_argument(
        "--flex-inputs", metavar="JSON", help="versioned extraction inputs and group choices"
    )
    group.add_argument(
        "--flex-history",
        metavar="DIR",
        help="read-only native database and optional selection.json",
    )
    return group


def add_plan(parser):
    group = _common(parser)
    group.add_argument(
        "--flex-plan-only",
        action="store_true",
        help="plan --trials across all tasks without tuning. -o writes a new report directory",
    )
    group.add_argument(
        "--flex-features",
        choices=("stock", "constant", "abi", "geometry", "kernel", "all"),
        help="audit row coverage and collisions across the eligible queue without fitting a model",
    )
    group.add_argument("--flex-seed", type=int, help="positive 32-bit generator seed (default 1)")
    group.add_argument("--flex-space", metavar="JSON", help="versioned generator options")
    group.add_argument(
        "--baseline",
        choices=["default", "trivial", "both"],
        help="report the specified controls (default both)",
    )
    group.add_argument(
        "--flex-resume", metavar="REPORT", help="verify a saved study and resume its budget"
    )
    group.add_argument("--flex-ledger", metavar="JSON", help="read a matching progress checkpoint")


def add_replay(parser):
    group = _common(parser)
    group.add_argument(
        "--flex-replay", metavar="REPORT", help="compile a complete saved FLEX selection only"
    )
    group.add_argument(
        "--flex-manifest",
        metavar="JSON",
        help="require an exact match to the prior executor manifest",
    )
    group.add_argument(
        "--include-simple-tasks",
        action="store_true",
        help="match a FLEX extraction that included small tasks",
    )


def requested(args):
    from tvm.driver.tvmc import TVMCException

    if getattr(args, "flex_plan_only", False) or getattr(args, "flex_replay", None):
        return True
    if (
        any(
            getattr(args, name, None) is not None
            for name in (
                "flex_inputs",
                "flex_history",
                "flex_features",
                "flex_seed",
                "flex_space",
                "baseline",
                "flex_resume",
                "flex_ledger",
                "flex_manifest",
            )
        )
        or (hasattr(args, "flex_replay") and args.include_simple_tasks)
    ):
        raise TVMCException(
            "Offline options require --flex-plan-only for tuning or --flex-replay for compilation."
        )
    return False
