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
"""MetaSchedule runner for a microTVM Project API template."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List

from tvm import micro
from tvm.contrib.popen_pool import PopenPoolExecutor
from tvm.meta_schedule.runner import EvaluatorConfig, PyRunner, RunnerFuture, RunnerInput
from tvm.meta_schedule.runner.rpc_runner import RPCRunnerFuture
from tvm.meta_schedule.runner.utils import alloc_argument_common, run_evaluator_common
from tvm.meta_schedule.utils import derived_object


def _evaluate(session, args_info, evaluator_config):
    """Release device arrays and packed functions before closing the session."""
    module = session.get_system_lib()
    module.entry_name = "default_function"
    args = alloc_argument_common(
        session.get_function("tvm.contrib.random.random_fill"), session.device, args_info, 1
    )
    return run_evaluator_common(module, session.device, evaluator_config, args)


def _run_project(template_dir, project_options, artifact_path, args_info, evaluator_config):
    """Run one artifact in its own project and propagate failures to the runner future."""
    with TemporaryDirectory() as work:
        project = micro.project.generate_project_from_mlf(
            template_dir, Path(work) / "project", artifact_path, project_options
        )
        project.build()
        project.flash()
        with micro.Session(project.transport()) as session:
            return _evaluate(session, args_info, evaluator_config)


@derived_object
class ProjectRunner(PyRunner):
    """Run CRT system libraries through the Project API without an external tracker.

    One worker is appropriate for a single physical board. More workers require
    a template that can operate independent device instances concurrently.
    """

    def __init__(
        self,
        template_dir,
        project_options=None,
        evaluator_config=None,
        max_workers=1,
        timeout_sec=90,
    ):
        super().__init__()
        self.template_dir = str(Path(template_dir).resolve())
        self.project_options = dict(project_options or {})
        self.evaluator_config = EvaluatorConfig._normalized(evaluator_config)
        self.timeout_sec = timeout_sec
        self.pool = PopenPoolExecutor(max_workers=max_workers, timeout=timeout_sec)

    def run(self, runner_inputs: List[RunnerInput]) -> List[RunnerFuture]:
        results = []
        for item in runner_inputs:
            future = self.pool.submit(
                _run_project,
                self.template_dir,
                self.project_options,
                str(item.artifact_path),
                tuple(arg.as_json() for arg in item.args_info),
                self.evaluator_config,
            )
            results.append(RPCRunnerFuture(future, self.timeout_sec))
        return results
