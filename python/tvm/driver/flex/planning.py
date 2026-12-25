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

"""FLEX-only preparation, explicit local measurements and replay."""

from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import Optional, Tuple

import tvm
from tvm.flex.dispatch import compiler as fc, space, tuning
from tvm.flex.dispatch.model import _Document, VERSION, _required
from tvm.relay.backend import Executor, Runtime


@dataclass(frozen=True)
class PlanInputs(_Document):
    """Reusable data for extraction. Keep the target and runtime in TVMC's regular options."""

    numerical: str = "relay-default-v1"
    protocol: str = "offline-v1"
    toolchain: str = "unspecified"
    groups: Tuple[fc.Group, ...] = ()
    conversion_us: object = None
    reuse_proof: Optional[str] = None
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "numerical", "protocol", "toolchain")
        prices = self.conversion_us
        if prices is not None:
            values = prices.values() if hasattr(prices, "values") else (prices,)
            if any(type(n) not in (int, float) or n <= 0 for n in values):
                raise ValueError("conversion_us requires positive prices")


def _extract(
    model,
    target,
    inputs,
    *,
    runtime=None,
    executor=None,
    pass_config=None,
    disable_qnn_legalize=None,
    include_simple_tasks=False,
    tflite_double_rounding=False,
):
    if not isinstance(inputs, PlanInputs):
        raise ValueError("expected PlanInputs")
    config = dict(pass_config or {})
    if tflite_double_rounding:
        config["tir.tflite_double_rounding"] = True
    return fc.extract(
        model.mod,
        target,
        model.params,
        runtime=runtime,
        executor=executor,
        pass_config=config,
        numerical=inputs.numerical,
        protocol=inputs.protocol,
        toolchain=inputs.toolchain,
        groups=inputs.groups,
        conversion_us=inputs.conversion_us,
        reuse_proof=inputs.reuse_proof,
        disable_qnn_legalize=disable_qnn_legalize,
        include_simple_tasks=include_simple_tasks,
    )


def plan(
    model,
    target,
    *,
    budget,
    seed=1,
    config=space.Config(),
    baseline="both",
    inputs=PlanInputs(),
    **options,
):
    """Return a restartable serial planner for a TVMC model without starting a tuner."""
    return tuning.create(
        _extract(model, target, inputs, **options),
        budget=budget,
        seed=seed,
        config=config,
        baseline=baseline,
    )


def replay(
    model,
    target,
    report,
    *,
    database=None,
    expected_manifest=None,
    mod_name="default",
    inputs=PlanInputs(),
    **options,
):
    """Build and audit a complete selection from an existing report or its JSON file."""
    if isinstance(report, (str, Path)):
        report = tuning.Report.from_json(Path(report).read_text())
    return tuning.replay(
        _extract(model, target, inputs, **options),
        report,
        database=database,
        expected_manifest=expected_manifest,
        mod_name=mod_name,
    )


def _load(args):
    from tvm.driver.tvmc.frontends import load_model
    from tvm.driver.tvmc.pass_config import parse_configs
    from tvm.driver.tvmc.qnn import configure_legalization
    from tvm.driver.tvmc.registry import reconstruct_registry_entity
    from tvm.driver.tvmc.target import reconstruct_target_args, target_from_cli

    if not args.target:
        raise ValueError("supply a FLEX --target")
    if any(args.disabled_pass or ()):
        raise ValueError("disabled passes are unsupported during planned lowering")
    for option in (
        "desired_layout",
        "mixed_precision",
        "use_vm",
        "ms_db",
        "tuning_records",
    ):
        if getattr(args, option, None):
            raise ValueError("--" + option.replace("_", "-") + " is incompatible with a FLEX study")
    if getattr(args, "trials_single", None) is not None:
        raise ValueError("--trials-single is incompatible with a shared budget")
    if getattr(args, "tasks", "all") != "all":
        raise ValueError("the global budget requires all tasks")
    if args.metascheduler_module_equality != "structural":
        raise ValueError("FLEX studies require structural equality")
    target, extra = target_from_cli(args.target, reconstruct_target_args(args))
    if extra:
        raise ValueError("a FLEX study takes one CPU target")
    target, _ = tvm.target.Target.canon_target_and_host(target, getattr(args, "target_host", None))
    if any(
        item.split("=", 1)[0].strip() != "tir.tflite_double_rounding"
        for item in args.pass_config or []
    ):
        raise ValueError("only the TFLite rounding pass option is supported in planned lowering")
    config = parse_configs(args.pass_config)
    configure_legalization(config, args.disable_legalize, args.disable_legalize_ops)
    options = dict(
        runtime=reconstruct_registry_entity(args, Runtime),
        executor=reconstruct_registry_entity(args, Executor),
        pass_config=config,
        include_simple_tasks=args.include_simple_tasks,
        tflite_double_rounding=args.tflite_double_rounding,
        inputs=PlanInputs.from_json(Path(args.flex_inputs).read_text())
        if args.flex_inputs
        else PlanInputs(),
    )
    if not Path(args.FILE).is_file():
        raise ValueError(f"input model does not exist: {args.FILE}")
    model = load_model(
        args.FILE,
        args.model_format,
        shape_dict=args.input_shapes,
        generate_missing_params=False,
        tflite_double_rounding=args.tflite_double_rounding,
    )
    return model, target, options


def _read_report(path):
    path = Path(path)
    path = path / "flex-report.json" if path.is_dir() else path
    return tuning.Report.from_json(path.read_text())


def _history(args):
    if args.flex_history:
        folder = Path(args.flex_history)
        if not folder.is_dir():
            raise ValueError("expected a local --flex-history directory")
        return folder
    source = getattr(args, "flex_resume", None) or getattr(args, "flex_replay", None)
    if source:
        path = Path(source)
        folder = path if path.is_dir() else path.parent
        if (folder / "database_workload.json").exists():
            return folder
    return None


def _write(directory, report, audit):
    folder = Path(directory)
    folder.mkdir(exist_ok=True, parents=True)
    files = {"flex-report.json": report.to_json(), "flex-summary.txt": report.render()}
    if audit is not None:
        files["flex-features.json"] = audit.to_json()
    if any((folder / name).exists() for name in (*files, "flex-features.json")):
        raise ValueError("report files already exist. Use another output directory")
    for name, value in files.items():
        with (folder / name).open("x") as stream:
            stream.write(value + "\n")


def _plan(args, model, target, options, database, trials_set):
    saved = _read_report(args.flex_resume) if args.flex_resume else None
    prior = saved.plan if saved else None
    config = (
        space.Config.from_json(Path(args.flex_space).read_text())
        if args.flex_space
        else (prior.manifest.config if prior else space.Config())
    )
    if getattr(args, "flex_evolutionary", False) and not config.evolutionary:
        config = replace(config, rules=(*config.rules, "llvm"))
    seed = args.flex_seed if args.flex_seed is not None else (prior.manifest.seed if prior else 1)
    baseline = args.baseline or (prior.baseline if prior else "both")
    budget = prior.budget if prior and not trials_set else args.trials
    planner = plan(
        model, target, budget=budget, seed=seed, config=config, baseline=baseline, **options
    )
    ledger = tuning.Ledger.load(args.flex_ledger) if args.flex_ledger else None
    live = getattr(args, "flex_live", False)
    if saved:
        # The local runner verifies the checkpoint and native history before
        # creating its directory. Avoid replaying every paid trace twice here.
        report = saved
        if not live or ledger is not None:
            checked = planner
            if planner.plan.search is not None:
                from tvm.flex.dispatch.tuning.adaptive import project

                checked = project(planner, saved)
            ledger = checked.resume(saved, database=database, updated=ledger)
            if ledger != saved.ledger:
                report = checked.report(ledger, observations=saved.external, database=database)
    else:
        observations = ()
        if database and (database / "selection.json").exists():
            observations = fc.Selection.from_json(
                (database / "selection.json").read_text()
            ).observations
        report = planner.report(ledger, observations=observations, database=database)
    audit = None
    if args.flex_features:
        from tvm.flex.dispatch import features

        modes = features.MODES if args.flex_features == "all" else (args.flex_features,)
        audit = features.audit_study(planner, modes=modes)
    if live:
        from tvm.flex.dispatch.tuning import host, local

        options = host.Options(args.number, args.repeat, args.min_repeat_ms or 0, args.timeout)
        local.tune(
            planner,
            args.output,
            options=options,
            previous=report,
            history=database,
            stop_after=args.flex_stop_after,
        )
        if audit is not None:
            with (Path(args.output) / "flex-features.json").open("x") as stream:
                stream.write(audit.to_json() + "\n")
    else:
        if args.output:
            _write(args.output, report, audit)
        print(report.render())
    if audit is not None:
        print(audit.render())


def _compile(args, model, target, options, database):
    report = _read_report(args.flex_replay)
    expected = (
        fc.Manifest.from_json(Path(args.flex_manifest).read_text()) if args.flex_manifest else None
    )
    factory = replay(
        model,
        target,
        report,
        database=database,
        expected_manifest=expected,
        mod_name=args.module_name,
        **options,
    )
    cross = args.cross_compiler
    if not cross and target.kind.name == "c" and args.output_format == "so":
        # The default TVM host exporter uses a C++ driver. FLEX emits C99.
        cross = os.environ.get("CC") or "cc"
    model.export_package(
        factory, args.output, cross, args.cross_compiler_options, args.output_format
    )


def drive(args, *, trials_set):
    """Handle only explicitly selected FLEX study paths, preserving TVMC argument validation."""
    from tvm.driver.tvmc import TVMCException

    try:
        model, target, options = _load(args)
        database = _history(args)
        if getattr(args, "flex_replay", None):
            _compile(args, model, target, options, database)
        else:
            _plan(args, model, target, options, database, trials_set)
    except (OSError, ValueError, TypeError, RuntimeError, tvm.error.TVMError) as err:
        raise TVMCException(str(err)) from err
    return 0
