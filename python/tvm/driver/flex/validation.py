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

"""Reproducible, synthetic-only host verification for the opt-in FLEX driver."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Tuple
from urllib.parse import quote

import numpy as np
from tvm.flex.dispatch import space, validation as v
from tvm.flex.dispatch.model import _Document, VERSION, _required
from tvm.flex.dispatch.validation import journal
from tvm.flex.dispatch.validation.protocol import freeze
from tvm.relay.backend import Executor, Runtime

from .planning import PlanInputs, _extract


@dataclass(frozen=True)
class Recipe(_Document):
    """One explicit, ordered simulation for each initial submission of a fixed plan."""

    plan: str
    simulations: Tuple[v.Simulation, ...]
    config: space.Config = space.Config()
    protocol: v.Protocol = v.Protocol()
    inputs: PlanInputs = PlanInputs()
    seed: int = 1
    baseline: str = "both"
    interface: str = "graph"
    include_simple_tasks: bool = False
    tflite_double_rounding: bool = False
    version: int = VERSION

    def _check(self):
        super()._check()
        _required(self, "plan")
        if self.interface not in ("graph", "c", "packed"):
            raise ValueError("expected graph or the direct C or packed CRT interface")
        if not self.simulations or any(
            len(s.samples) != self.protocol.repeats for s in self.simulations
        ):
            raise ValueError("one simulation with the declared repeats is required per attempt")

    def options(self):
        """Use the same runtime and pass options as offline planning and replay."""
        options = {
            "include_simple_tasks": self.include_simple_tasks,
            "tflite_double_rounding": self.tflite_double_rounding,
        }
        if self.interface != "graph":
            packed = self.interface == "packed"
            options.update(
                runtime=Runtime("crt", {"system-lib": packed}),
                executor=Executor(
                    "aot", {"interface-api": self.interface, "unpacked-api": not packed}
                ),
            )
        return options


def write_vectors(path, *, inputs, outputs, cases):
    """Serialize named model inputs, ordered results and physical task cases without pickle."""
    arrays = {"input." + quote(k, safe=""): freeze(x) for k, x in inputs.items()}
    for i, y in enumerate(outputs):
        arrays[f"output.{i}"] = freeze(y)
    for task, case in cases.items():
        name = "task." + quote(task, safe="")
        for i, x in enumerate(case.inputs):
            arrays[f"{name}.input.{i}"] = x
        (arrays[f"{name}.output"],) = case.outputs
    with Path(path).open("xb") as stream:
        np.savez(stream, **arrays)


def _vectors(path, base):
    with np.load(path, allow_pickle=False) as archive:
        remaining = set(archive.files)
        if len(remaining) != len(archive.files):
            raise ValueError("duplicate array in validation vectors")

        def take(name):
            if name not in remaining:
                raise ValueError(f"missing vector {name}")
            remaining.remove(name)
            return archive[name]

        inputs = {
            p.name_hint: take("input." + quote(p.name_hint, safe=""))
            for p in base._typed["main"].params
        }
        outputs = []
        while f"output.{len(outputs)}" in remaining:
            outputs.append(take(f"output.{len(outputs)}"))
        cases = {}
        for task in base.search_tasks:
            name = "task." + quote(task, safe="")
            count = len(base.tasks[task].dispatched[0]["main"].params) - 1
            cases[task] = v.Case(
                tuple(take(f"{name}.input.{i}") for i in range(count)), (take(f"{name}.output"),)
            )
        if remaining:
            raise ValueError("unexpected arrays in validation vectors")
        return inputs, tuple(outputs), cases


def _study(args, recipe):
    from tvm.driver.tvmc.frontends import load_model

    model = load_model(
        args.FILE,
        generate_missing_params=False,
        tflite_double_rounding=recipe.tflite_double_rounding,
    )
    base = _extract(model, args.target, recipe.inputs, **recipe.options())
    inputs, outputs, cases = _vectors(args.vectors, base)
    count = len(recipe.simulations)
    spec = v.create(
        base,
        inputs=inputs,
        outputs=outputs,
        cases=cases,
        budget=count,
        protocol=recipe.protocol,
        seed=recipe.seed,
        config=recipe.config,
        baseline=recipe.baseline,
    )
    plan = spec.planner.plan
    if recipe.plan != plan.id or count != len(plan.initial):
        raise ValueError("the simulation recipe belongs to a different plan or budget")
    return spec


def _artifact(path, text, verify):
    data = (text + "\n").encode()
    if verify or path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"inconsistent saved {path.name}")
    else:
        journal.publish_new(path, data)


def drive(args):
    """Resume by paid ordinal. An incomplete or failed selection never yields a certificate."""
    recipe = Recipe.from_json(Path(args.recipe).read_text())
    verify = args.verify is not None
    if args.steps is not None and (args.steps < 1 or verify):
        raise ValueError("--steps must be positive and requires creation or resume")
    if args.mlf and (verify or recipe.interface == "graph" or Path(args.mlf).exists()):
        raise ValueError("--mlf requires a fresh CRT destination during creation or resume")
    spec = _study(args, recipe)
    root = Path(args.output or args.resume or args.verify).resolve()
    if args.output:
        session = v.Session.create(spec, root)
        _artifact(root / "recipe.json", recipe.to_json(), False)
    else:
        _artifact(root / "recipe.json", recipe.to_json(), True)
        session = (v.Session.open_completed if verify else v.Session.resume)(
            spec, root, simulations=recipe.simulations
        )
    print(f"FLEX synthetic validation {recipe.plan}. No measured durations.")
    paid = len(session.ledger.attempts)
    if not verify:
        for sim in recipe.simulations[paid : paid + args.steps if args.steps else None]:
            item = session.step(sim)
            print(item.id, item.status, *item.reasons)
    report = session.report()
    if report.progress.remaining:
        print(f"Saved {report.progress.submitted} submissions. Resume to finish.")
        return
    bound = replace(recipe.inputs, protocol=spec.contract.key)
    _artifact(root / "flex-inputs.json", bound.to_json(), verify)
    _artifact(root / "flex-report.json", report.to_json(), verify)
    _artifact(root / "flex-summary.txt", report.render(), verify)
    proof = root / "verification.json"
    previous = v.Verification.from_json(proof.read_text()) if verify or proof.exists() else None
    checked = session.verify(expected=previous, mlf=args.mlf)
    _artifact(root / "flex-manifest.json", checked.manifest.to_json(), verify)
    _artifact(proof, checked.to_json(), verify)
    print(
        f"Verified {len(checked.outputs)} outputs and {len(checked.manifest.invocations)} executor calls."
    )
