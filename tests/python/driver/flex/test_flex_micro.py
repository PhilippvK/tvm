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
"""FLEX project parsing and runner metadata, with all board interactions mocked."""

import sys
from unittest.mock import Mock

import pytest

from tvm.driver.flex.main import main
from tvm.driver.tvmc import micro, runner


pytestmark = pytest.mark.skipif(not micro.SUPPORT_MICRO, reason="microTVM unavailable")


@pytest.fixture
def project_api(tmp_path, monkeypatch):
    # Every invocation must discover just its own project's options.
    monkeypatch.setattr(sys, "argv", ["unrelated", "micro", "build", "bogus"])
    template = Mock()
    generated = Mock()
    info = {
        "model_library_format_path": str(tmp_path / "model.tar"),
        "project_options": [
            {
                "name": "board",
                "type": "str",
                "help": "Board identifier",
                "choices": ["m4", "m7"],
                "default": None,
                "required": ["generate_project"],
                "optional": ["build", "flash", "open_transport"],
            }
        ],
    }
    template.info.return_value = info
    generated.info.return_value = info
    monkeypatch.setattr(
        micro.project.TemplateProject, "from_directory", Mock(return_value=template)
    )
    monkeypatch.setattr(
        micro.project.GeneratedProject, "from_directory", Mock(return_value=generated)
    )
    monkeypatch.setattr(micro.project, "generate_project_from_mlf", Mock())
    (tmp_path / "model.tar").touch()
    return generated


@pytest.mark.parametrize("create", ["create", "create-project"])
def test_micro_create(create, tmp_path, project_api, capsys):
    work = str(tmp_path / "work")
    archive = str(tmp_path / "model.tar")
    args = ["micro", create, work, archive, "template", "--template-dir", str(tmp_path)]
    generate = micro.project.generate_project_from_mlf
    assert main(args) == 2
    assert "--project-option" in capsys.readouterr().err
    assert main([*args, "--project-option", "board=m0"]) == 4
    assert "m0" in capsys.readouterr().err
    generate.assert_not_called()
    assert main([*args, "--project-option", "board=m4"]) == 0
    generate.assert_called_once_with(str(tmp_path), work, archive, {"board": "m4"})


def test_build_and_flash(tmp_path, project_api):
    options = ["template", "--template-dir", str(tmp_path), "--project-option", "board=m7"]
    assert main(["micro", "build", str(tmp_path), *options]) == 0
    project_api.build.assert_called_once_with()
    (tmp_path / "build").mkdir()
    assert main(["micro", "flash", str(tmp_path), *options]) == 0
    project_api.flash.assert_called_once_with()
    assert micro.project.GeneratedProject.from_directory.call_args.kwargs["options"] == {
        "board": "m7"
    }


def test_micro_run(tmp_path, project_api, monkeypatch, capsys):
    package, execute = Mock(), Mock()
    monkeypatch.setattr(runner, "TVMCPackage", package)
    monkeypatch.setattr(runner, "run_module", execute)
    args = ["micro", "run", str(tmp_path)]
    assert main([*args, "--list-options"]) == 0
    assert "board" in capsys.readouterr().out
    assert main([*args, "--project-option", "unknown=m4"]) == 4
    execute.assert_not_called()
    assert main([*args, "--project-option", "board=m4"]) == 0
    package.assert_called_once_with(package_path=tmp_path / "model.tar", project_dir=tmp_path)
    assert execute.call_args.args[1] == "micro"
    assert execute.call_args.kwargs["options"] == {"board": "m4"}
    assert main(["run", "--device", "micro", str(tmp_path)]) == 0
    assert execute.call_count == 2
