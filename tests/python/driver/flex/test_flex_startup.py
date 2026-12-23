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
"""Keep command discovery independent of the legacy tensor intrinsic catalogs."""

import subprocess
import sys
import textwrap


def test_help_avoids_tensor_intrinsic_registration():
    # A fresh process is essential. Other tests may already have constructed TuneContexts.
    probe = textwrap.dedent(
        """
        import sys
        from tvm.driver import flex
        assert 'tvm.driver.tvmc' not in sys.modules
        from tvm.driver.flex.main import main
        for args in (["--version"], ["--help"], ["micro", "--help"],
                     ["validate", "--help"], ["intrin", "query", "--help"], ["intrin", "load", "--help"],
                     ["compile", "--help"], ["tune", "--help"], ["run", "--help"]):
            assert main(args) == 0
            assert 'tvm.tir.tensor_intrin' not in sys.modules, args
            assert 'tvm.meta_schedule.database.db_utils' not in sys.modules, args
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
