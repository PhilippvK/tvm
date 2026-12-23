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
"""FLEX driver for the Relay compiler. Import TVMC only on first use."""

__all__ = [
    "load",
    "compile",
    "tune",
    "run",
    "describe",
    "Model",
    "Package",
    "Result",
    "plan",
    "replay",
    "PlanInputs",
]

_ALIASES = {
    "load": "load",
    "compile": "compile",
    "run": "run",
    "Model": "TVMCModel",
    "Package": "TVMCPackage",
    "Result": "TVMCResult",
}


def __getattr__(name):
    if name in ("plan", "replay", "PlanInputs"):
        from . import planning

        return getattr(planning, name)
    if name not in _ALIASES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from tvm.driver import tvmc

    return getattr(tvmc, _ALIASES[name])


def describe(model, *, tflite_double_rounding=False):
    """Describe a loaded TVMC model, preserving its import and rounding policy."""
    return model.workload_report(tflite_double_rounding=tflite_double_rounding)


def assess(model, target, *, runtime=None, tflite_double_rounding=False):
    """Return a FLEX profile assessment of a loaded source model without lowering it."""
    from tvm.flex.target import assess as assess_workload

    report = describe(model, tflite_double_rounding=tflite_double_rounding)
    return assess_workload(target, report, runtime=runtime)


def _validate_tuner(options):
    """Reject contradictory API and JSON settings before any tuning work."""
    if (
        options.get("enable_autoscheduler")
        or options.get("enable_metascheduler", True) is not True
        or "tuner" in options
        or any(name.startswith("autoscheduler_") for name in options)
    ):
        raise ValueError("FLEX supports only MetaSchedule. Remove conflicting tuner options.")


def tune(tvmc_model, target, **options):
    """Tune a TVMC model using MetaSchedule and TVMC's keyword options.

    AutoTVM and AutoScheduler selections raise ValueError. Pass tuning_records
    for the output and prior_records to reuse an existing database.
    """
    from tvm.driver import tvmc

    _validate_tuner(options)
    options["enable_metascheduler"] = True
    return tvmc.tune(tvmc_model, target=target, **options)
