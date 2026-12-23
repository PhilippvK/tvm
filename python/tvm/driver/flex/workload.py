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

"""Inspect a source workload. Keep command help independent of TVMC and frontends."""

import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys


_FORMATS = ("onnx", "relay", "tflite")


def _shapes(value):
    from tvm.driver.tvmc.shape_parser import parse_shape_string

    return parse_shape_string(value)


def _parser():
    parser = argparse.ArgumentParser(prog="flex workload", allow_abbrev=False)
    actions = parser.add_subparsers(required=True, dest="action")
    show = actions.add_parser(
        "show",
        help="describe typed Relay calls and bound weights",
        description="Inspect a source graph before target-specific rewrites.",
        allow_abbrev=False,
    )
    show.add_argument("model", type=Path, help="model path. Unbound Relay arguments remain inputs")
    add_model_options(show)
    return parser, show


def add_model_options(show):
    """Share frontend flags with metadata-only intrinsic inspection."""
    show.add_argument("--model-format", choices=_FORMATS, help="infer from the filename by default")
    show.add_argument(
        "--input-shapes",
        type=_shapes,
        metavar="SHAPES",
        help="TVMC input shapes, e.g. 'x:[1,3,32,32]'",
    )
    show.add_argument(
        "--tflite-double-rounding",
        action="store_true",
        help="enable TFLite integer import and Q31 rounding",
    )
    show.add_argument("--json", action="store_true", help="write canonical versioned JSON")


def _defaults(root, show):
    from tvm.driver.tvmc.config_options import read_and_convert_json_into_dict

    config = read_and_convert_json_into_dict(root)
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON configuration object")
    allowed = {"model_format", "input_shapes", "tflite_double_rounding"}
    options = {k.replace("-", "_"): v for k, v in config.items() if k.replace("-", "_") in allowed}
    if options.get("model_format", "relay") not in _FORMATS:
        raise ValueError("Unknown model-format")
    if "input_shapes" in options and not isinstance(options["input_shapes"], str):
        raise ValueError("Expected a TVMC input-shapes string")
    if not isinstance(options.get("tflite_double_rounding", False), bool):
        raise ValueError("Expected a boolean tflite-double-rounding option")
    show.set_defaults(**options)


def _load(args):
    from tvm.driver.tvmc import frontends, TVMCException

    if not args.model.is_file():
        raise ValueError(f"Model file {args.model} does not exist")
    fmt = args.model_format or frontends.guess_frontend(str(args.model)).name()
    if fmt not in _FORMATS:
        raise ValueError(f"Unsupported model format {fmt!r}")
    try:
        return frontends.load_model(
            str(args.model),
            model_format=fmt,
            shape_dict=args.input_shapes,
            tflite_double_rounding=args.tflite_double_rounding,
            generate_missing_params=False,
        )
    except TVMCException:
        raise
    except Exception as err:  # Frontends also raise package-specific decoding errors.
        raise TVMCException(f"Cannot load {args.model}. {err}") from err


def main(root):
    """Return FLEX status codes and keep the JSON stream free of frontend messages."""
    parser, show = _parser()
    if root.config == "default":
        args = parser.parse_args(root.arguments)
    from tvm.driver.tvmc import TVMCException, TVMCImportError
    from tvm.error import TVMError
    from tvm.flex.workload import format_summary
    from . import describe

    try:
        if root.config != "default":
            _defaults(root, show)
            args = parser.parse_args(root.arguments)
        with redirect_stdout(sys.stderr):
            model = _load(args)
            report = describe(model, tflite_double_rounding=args.tflite_double_rounding)
        print(report.to_json() if args.json else format_summary(report))
        return 0
    except TVMCImportError as err:
        print(f"Missing optional dependency {err}. Install tvm[flex-frontends].", file=sys.stderr)
        return 5
    except (OSError, ValueError, TypeError, TVMCException, TVMError) as err:
        print(f"flex workload show error. {err}", file=sys.stderr)
        return 4
