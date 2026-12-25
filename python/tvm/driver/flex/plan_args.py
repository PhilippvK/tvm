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
    group = parser.add_argument_group("FLEX dispatch studies")
    group.add_argument(
        "--flex-inputs", metavar="JSON", help="versioned extraction inputs and group choices"
    )
    group.add_argument(
        "--flex-history",
        metavar="DIR",
        help="read-only native database and optional selection.json",
    )
    return group


def add_plan(parser, *, local=False):
    group = _common(parser)
    mode = group.add_mutually_exclusive_group()
    if local:
        mode.add_argument(
            "--flex-live",
            action="store_true",
            help="measure a FLEX queue on this CPU and show a live Rich dispatch table. Use a fresh -o directory",
        )
        group.add_argument(
            "--flex-evolutionary",
            action="store_true",
            help="add seeded LLVM MetaSchedule search to ordinary INT8 dense tasks in a host FLEX study",
        )
        group.add_argument(
            "--flex-stop-after",
            type=int,
            metavar="N",
            help="pause after N new live proposals, preserving the original --trials budget",
        )
    mode.add_argument(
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

    if getattr(args, "flex_live", False):
        if args.rpc_key or args.rpc_tracker or args.flex_ledger:
            raise TVMCException("--flex-live requires local measurements and its own saved ledger.")
        if args.flex_history and not args.flex_resume:
            raise TVMCException("Use --flex-resume with a verified FLEX live directory.")
        return True
    if getattr(args, "flex_evolutionary", False) and not args.flex_plan_only:
        raise TVMCException("--flex-evolutionary requires --flex-live or --flex-plan-only.")
    if getattr(args, "flex_stop_after", None) is not None:
        raise TVMCException("--flex-stop-after requires --flex-live.")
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
            "Offline options require --flex-plan-only for tuning or --flex-replay for compilation. Host tuning also supports --flex-live."
        )
    return False


def validate(root):
    """Keep heavy compiler imports out of the help path."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="flex validate",
        description="Check host outputs using synthetic timings only. No live tuning or device access.",
        allow_abbrev=False,
    )
    parser.add_argument("FILE", help="source model")
    parser.add_argument("--target", required=True, help="FLEX host or portable CRT target string")
    parser.add_argument(
        "--recipe", required=True, metavar="JSON", help="versioned plan and synthetic observations"
    )
    parser.add_argument(
        "--vectors", required=True, metavar="NPZ", help="model and physical task reference tensors"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-o", "--output", metavar="DIR", help="create a fresh session")
    mode.add_argument(
        "--resume", metavar="DIR", help="recover a session and continue from its next submission"
    )
    mode.add_argument(
        "--verify",
        metavar="DIR",
        help="rebuild and recheck a completed session without writing evidence",
    )
    parser.add_argument(
        "--steps", type=int, help="submit at most this many new attempts before stopping"
    )
    parser.add_argument("--mlf", metavar="TAR", help="publish a verified CRT model to a fresh path")
    args = parser.parse_args(root.arguments)

    from tvm.driver.tvmc import TVMCException, TVMCImportError
    from tvm.error import TVMError
    from tvm.flex import FlexTargetError

    try:
        if root.config != "default":
            raise ValueError("use a versioned validation recipe instead of TVMC config")
        from .validation import drive

        drive(args)
        return 0
    except (ImportError, TVMCImportError) as err:
        print(str(err), file=sys.stderr)
        return 5
    except (OSError, ValueError, TypeError, TVMCException, TVMError, FlexTargetError) as err:
        print(f"flex validate error. {err}", file=sys.stderr)
        return 4
