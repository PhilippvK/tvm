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
"""Command-line entry point for FLEX."""

import argparse
import logging
import sys

import tvm

from . import _validate_tuner


def _root(argv):
    """Parse global options without importing the command implementations."""
    parser = argparse.ArgumentParser(
        prog="flex",
        description="Inspect, compile, tune and run Relay models or manage MetaSchedule databases.",
        epilog="Use flex <command> --help for options or flex micro --help for project commands.",
        allow_abbrev=False,
        add_help=False,
    )
    parser.add_argument("--config", default="default", help="TVMC JSON configuration file")
    # TVMC accepts --config both before and after the command.
    config, remaining = parser.parse_known_args(argv)
    parser.add_argument("-h", "--help", action="help", help="show this help message and exit")
    parser.add_argument("--version", action="version", version=tvm.__version__)
    parser.add_argument("-v", "--verbose", action="count", default=0, help="increase verbosity")
    parser.add_argument(
        "command",
        nargs="?",
        choices=("compile", "tune", "run", "micro", "db", "workload", "intrin", "validate"),
    )
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    root = parser.parse_args(remaining)
    if root.command is None:
        parser.print_help(sys.stderr)
    root.config = config.config
    return root


def _dispatch(root):
    """Construct only the requested command using a fresh parser and explicit argv."""
    from tvm.driver.tvmc import TVMCException, autotuner, compiler, config_options, micro, runner

    try:
        config = config_options.read_and_convert_json_into_dict(root)
        if not isinstance(config, dict):
            raise ValueError("expected a JSON object")
        reserved = {"func", "subcommand_handler", "valid_options", "mlf_path"}
        if reserved.intersection(key.replace("-", "_") for key in config):
            raise ValueError(
                "configuration cannot replace internal command handlers or project metadata"
            )
        defaults = config_options.convert_config_json_to_cli(config)
        if root.command == "tune" or (root.command == "micro" and root.arguments[:1] == ["tune"]):
            _validate_tuner({key: value for entry in defaults for key, value in entry.items()})
    except (OSError, ValueError, TypeError, KeyError) as err:
        raise TVMCException(f"Invalid configuration {root.config!r}. {err}") from err

    from . import plan_args

    argv = [root.command, *root.arguments]
    parser = argparse.ArgumentParser(prog="flex", add_help=False, allow_abbrev=False)
    commands = parser.add_subparsers()
    if root.command == "compile":
        plan_args.add_replay(compiler.add_compile_parser(commands, parser, defaults))
    elif root.command == "tune":
        plan_args.add_plan(
            autotuner.add_tune_parser(commands, parser, defaults, metaschedule_only=True),
            local=True,
        )
    elif root.command == "run":
        runner.add_run_parser(commands, parser, defaults, argv=argv)
    else:
        if not micro.SUPPORT_MICRO:
            raise TVMCException("Build TVM with USE_MICRO=ON for micro commands.")
        micro.add_micro_parser(
            commands,
            parser,
            defaults,
            argv=argv,
            include_run=True,
            metaschedule_only=True,
            configure_tune=plan_args.add_plan,
            offline_tune=root.arguments[:1] == ["tune"]
            and (
                "--flex-plan-only" in root.arguments
                or any(d.get("flex_plan_only") is True for d in defaults)
            ),
        )

    args = parser.parse_args(argv)
    logger = logging.getLogger("TVMC")
    previous = logger.level
    try:
        logger.setLevel(logging.ERROR - 10 * min(3, root.verbose + getattr(args, "verbose", 0)))
        if plan_args.requested(args):
            from .planning import drive

            return drive(
                args,
                trials_set=any(a.split("=", 1)[0] == "--trials" for a in argv)
                or any("trials" in d for d in defaults),
            )
        return args.func(args) or 0
    finally:
        logger.setLevel(previous)


def _main(argv):
    root = _root(argv)
    if not root.command:
        return 1
    if root.command == "validate":
        from . import plan_args

        return plan_args.validate(root)
    if root.command == "intrin":
        from . import intrin

        return intrin.main(root)
    if root.command == "workload":
        from . import workload

        return workload.main(root)
    if root.command == "db":
        from . import db

        return db.main(root.arguments, root.config)
    from tvm.driver.tvmc import TVMCException, TVMCImportError
    from tvm.flex import FlexTargetError

    try:
        return _dispatch(root)
    except TVMCImportError as err:
        print(
            f"Missing optional dependency {err!s}. Install it in the active environment.",
            file=sys.stderr,
        )
        return 5
    except (TVMCException, FlexTargetError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 4


def main(argv=None):
    """Return an exit status. Only the console entry point exits the process."""
    try:
        return _main(sys.argv[1:] if argv is None else list(argv))
    except SystemExit as exc:
        # argparse and some TVMC project handlers signal errors through sys.exit.
        if isinstance(exc.code, int):
            return exc.code
        if exc.code is None:
            return 0
        print(exc.code, file=sys.stderr)
        return 1
