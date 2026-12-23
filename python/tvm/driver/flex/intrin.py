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

"""Inspect intrinsic metadata and write validated manifests without compiling code."""

import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys

from . import workload


def _parser():
    parser = argparse.ArgumentParser(prog="flex intrin", allow_abbrev=False)
    actions = parser.add_subparsers(required=True, dest="action")
    load = actions.add_parser(
        "load", allow_abbrev=False, help="validate and write a canonical catalog"
    )
    load.add_argument(
        "--catalog", type=Path, help="local JSON file, default is the packaged catalog"
    )
    load.add_argument("--output", type=Path, required=True, help="destination JSON file")
    query = actions.add_parser(
        "query", allow_abbrev=False, help="explain target and layer compatibility"
    )
    query.add_argument("--target", required=True, help="C or LLVM target with -device=flex_cpu")
    query.add_argument(
        "--runtime", choices=("cpp", "crt"), help="defaults to the profile's first mode"
    )
    query.add_argument("--model", type=Path, help="optional Relay, ONNX or TFLite model")
    workload.add_model_options(query)
    return parser, query


def _load(args):
    from tvm.flex.intrin import builtin_catalog, load_catalog

    catalog = load_catalog(args.catalog) if args.catalog else builtin_catalog()
    text = catalog.to_json() + "\n"
    try:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    except FileExistsError:
        if args.output.read_text(encoding="utf-8") != text:
            raise ValueError(f"{args.output} already exists with different contents") from None
    print(f"{len(catalog.entries)} kernels in {args.output}  {catalog.digest}")


def _inspect(args):
    from tvm.target import Target
    from tvm.flex.target import resolve
    from tvm.flex.intrin.match import entries_for

    target = Target(args.target)
    state = resolve(target, runtime=args.runtime)
    layers = ()
    if args.model is not None:
        from tvm.driver.tvmc import TVMCException, TVMCImportError
        from . import assess

        try:
            model = workload._load(args)
        except TVMCImportError as err:
            raise ImportError(
                f"Missing optional dependency {err}. Install tvm[flex-frontends]."
            ) from err
        except TVMCException as err:
            raise ValueError(str(err)) from err
        result = assess(
            model, target, runtime=args.runtime, tflite_double_rounding=args.tflite_double_rounding
        )
        layers = result.layers
    return dict(
        version=1,
        profile=state.profile.name,
        target_digest=state.digest,
        runtime=state.runtime.mode,
        requested=state.requested,
        enabled=state.enabled,
        unavailable=state.unavailable,
        entries=tuple(k for f in state.requested for k in entries_for(state, f)),
        layers=layers,
    )


def _show(data):
    print(f"{data['profile']}  {data['runtime']}  {data['target_digest']}")
    if not data["requested"]:
        print("Scalar only. Supply -intrinsics to request a family.")
    for family in data["requested"]:
        ids = [k.id for k in data["entries"] if k.family == family]
        print(f"  {family}  {data['unavailable'].get(family,', '.join(ids))}")
    for layer in data["layers"]:
        print(f"{layer.occurrence_id}  {layer.selected or 'scalar'}")
        for candidate in layer.candidates:
            status = ", ".join(f"{r.code} ({r.detail})" for r in candidate.reasons) or "eligible"
            print(f"  {candidate.kernel_id or candidate.family}  {status}")


def main(root):
    """Report only metadata. Stage 6 registration happens in the consuming process."""
    from tvm.error import TVMError
    from tvm.flex._schema import canonical_json

    parser, query = _parser()
    try:
        if root.config != "default":
            workload._defaults(root, query)
        args = parser.parse_args(root.arguments)
        if args.action == "load":
            _load(args)
        else:
            with redirect_stdout(sys.stderr):
                result = _inspect(args)
            if args.json:
                print(canonical_json(result))
            else:
                _show(result)
        return 0
    except ImportError as err:
        print(str(err), file=sys.stderr)
        return 5
    except (OSError, ValueError, TypeError, TVMError) as err:
        print(f"flex intrin error. {err}", file=sys.stderr)
        return 4
