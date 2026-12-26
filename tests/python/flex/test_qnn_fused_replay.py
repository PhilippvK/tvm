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

"""Exercise nontrivial MS replay, memory accounting and standalone C ABI for fused QNN."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tvm
from tvm import meta_schedule as ms, relay
from tvm.relay.backend import Executor, Runtime

from compiler_fixtures import extract, fc, get_task, native
from qnn_fixtures import (
    DOUBLE,
    COVER,
    FUSE,
    convolution_columns,
    dense_chain,
    execute,
    host,
    matrix,
)


@pytest.mark.parametrize("kind", ["llvm", "c"])
@pytest.mark.parametrize("column", ["graph.option2", "graph.option3"])
@pytest.mark.parametrize("conv", [False, True])
def test_local_accumulator_trace(kind, column, conv):
    if conv:
        ex, x, (ref,) = convolution_columns(kind)
    else:
        mod, x, ref = dense_chain()
        ex = matrix(mod, kind)
    db = ms.database.MemoryDatabase()
    task = get_task(ex, column)
    original = native(db, ex, task, 1)
    compact = native(db, ex, task, 2, trace=fc.fused_trace(ex, task.id))
    records = [original, compact]
    if conv:
        records.append(native(db, ex, get_task(ex, "graph.option2", 1), 4))
    fast = fc.select_graph(ex, records, database=db)
    assert fast.calls["call0"].record == original.id
    if conv:
        # The following depthwise layer owns the chain peak. Reducing the
        # producer alone cannot rescue a budget below that simultaneous live set.
        with pytest.raises(ValueError, match="call3: workspace"):
            fc.select_graph(ex, records, database=db, workspace_bytes=fast.peak_bytes - 1)
        slow = fc.select_graph(ex, records[1:], database=db)
        assert slow.peak_bytes == fast.peak_bytes
    else:
        slow = fc.select_graph(ex, records, database=db, workspace_bytes=fast.peak_bytes - 1)
        assert slow.peak_bytes < fast.peak_bytes
    assert slow.calls["call0"].record == compact.id
    assert slow.calls["call0"].temporary_bytes < fast.calls["call0"].temporary_bytes
    assert slow.total_us == fast.total_us + 1
    if not task.canonicalize:
        assert slow.calls["call0"].temporary_bytes == 4
    built = fc.build(ex, slow, database=db)
    np.testing.assert_array_equal(execute(built, x=x)[0], ref)
    with pytest.raises(ValueError, match="fused"):
        fc.fused_trace(ex, get_task(ex, "graph.base").id)


def test_native_database_fresh_process(tmp_path):
    mod, x, ref = dense_chain()
    ex = matrix(mod)
    db = ms.database.JSONDatabase(work_dir=str(tmp_path))
    task = get_task(ex, "graph.option3")
    observation = native(db, ex, task, 2, trace=fc.fused_trace(ex, task.id))
    plan = fc.select_graph(ex, [observation], database=db)
    (tmp_path / "selection.json").write_text(plan.to_json())
    factory = fc.build(ex, plan, database=db)
    (tmp_path / "manifest.json").write_text(factory.flex_manifest.to_json())
    np.testing.assert_array_equal(execute(factory, x=x)[0], ref)
    # Force reconstruction of both the extraction and the native scheduled module.
    child = subprocess.run(
        [sys.executable, "-B", "-c", _CHILD, str(tmp_path)],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stderr[-1600:]


_CHILD = """from pathlib import Path
import sys
import numpy as np
from tvm import meta_schedule as ms
from compiler_fixtures import fc
from qnn_fixtures import matrix
from qnn_fixtures import dense_chain,execute

root=Path(sys.argv[1])
mod,x,ref=dense_chain()
ex=matrix(mod)
plan=fc.GraphSelection.from_json((root/"selection.json").read_text())
db=ms.database.JSONDatabase(work_dir=str(root))
assert len(db.get_all_tuning_records())==1
expected=fc.Manifest.from_json((root/"manifest.json").read_text())
built=fc.build(ex,plan,database=db)
assert built.flex_manifest==expected
np.testing.assert_array_equal(execute(built,x=x)[0],ref)
"""


def test_c_aot_crt_host_link_and_run(tmp_path):
    from tvm.flex.dispatch.validation import crt
    from tvm.flex.dispatch.validation.protocol import Case, Protocol
    from tvm.flex.dispatch.validation.verify import run_worker
    from tvm.micro import export_model_library_format

    mod, x, ref = dense_chain()
    ex = extract(
        mod,
        target="c -device=flex_cpu -profile=portable_crt",
        executor=Executor("aot", {"interface-api": "c", "unpacked-api": True}),
        runtime=Runtime("crt", {"system-lib": False}),
        pass_config=DOUBLE,
        per_call={"call0": [fc.Implementation(qnn="direct", fuse=FUSE)]},
    )
    db = ms.database.MemoryDatabase()
    task = get_task(ex, "graph.option1")
    rec = native(db, ex, task, 1, trace=fc.fused_trace(ex, task.id))
    plan = fc.select_graph(ex, [rec], database=db)
    built = fc.build(ex, plan, database=db)
    (invocation,) = built.flex_manifest.invocations
    assert invocation.covered == COVER and invocation.record == rec.id
    archive = tmp_path / "model.tar"
    export_model_library_format(built, archive)
    functions = crt._metadata(archive, tmp_path)
    (main,) = functions["main"]
    crt._check_header(tmp_path, ("x",), ("output",), main["workspace_size_bytes"])
    case = Case((x,), (ref,))
    protocol = Protocol()
    lib = crt._compile(tmp_path, "c", case, protocol)
    (actual,) = run_worker(crt._invoke, (str(lib), case, protocol), protocol)
    np.testing.assert_array_equal(actual, ref)


@pytest.mark.parametrize("kind", ["c", "llvm"])
@pytest.mark.parametrize("groups,split", [(1, False), (2, False), (4, True)])
def test_padded_reduction_fused_stores(kind, groups, split):
    from tvm import relay
    from spatial_fixtures import sample
    from qnn_fixtures import requantize_reference

    mod, feed, ref = sample(groups=groups, split=split, zero=9)
    anchor = mod["main"].body
    c = relay.const
    b = np.arange(8, dtype="int32") - 17
    scale = anchor.args[5].data.numpy() * 0.25
    out = relay.qnn.op.requantize(
        relay.nn.bias_add(anchor, c(b), axis=1),
        c(scale),
        c(0),
        c(1.0),
        c(-5),
        axis=1,
        out_dtype="int8",
    )
    expected = requantize_reference(ref + b.reshape(1, 8, 1, 1), scale.reshape(1, 8, 1, 1))
    ex = matrix(tvm.IRModule.from_expr(out), kind)
    for name in ("graph.option2", "graph.option3"):
        task = get_task(ex, name)
        db = ms.database.MemoryDatabase()
        rec = native(db, ex, task, 1, trace=fc.fused_trace(ex, task.id))
        plan = fc.select_graph(ex, [rec], database=db)
        factory = fc.build(ex, plan, database=db)
        np.testing.assert_array_equal(execute(factory, **feed)[0], expected)


@pytest.mark.parametrize("kind", ["c", "llvm"])
def test_two_fused_occurrences_share_history_but_each_runs_once(kind):
    mod, x, ref = dense_chain()
    original = mod["main"]
    y = relay.var("y", shape=x.shape, dtype="int8")
    right = relay.bind(original.body, {original.params[0]: y})
    pair = tvm.IRModule.from_expr(relay.Tuple([original.body, right]))
    impl = fc.Implementation(qnn="direct", fuse=FUSE)
    ex = extract(
        pair,
        target=host(kind),
        pass_config=DOUBLE,
        per_call={"call0": [impl], "call3": [impl]},
    )
    left_task = get_task(ex, "graph.option1")
    assert left_task.id == get_task(ex, "graph.option1", 1).id
    assert ex.tasks[left_task.id].weight == 2

    db = ms.database.MemoryDatabase()
    rec = native(db, ex, left_task, 3, trace=fc.fused_trace(ex, left_task.id))
    plan = fc.select_graph(ex, [rec], database=db)
    assert plan.total_us == 6 and not plan.charges
    expected = (COVER, ("call3", "call4", "call5"))
    assert tuple(plan.calls[c[0]].covered for c in expected) == expected
    built = fc.build(ex, plan, database=db)
    uses = built.flex_manifest.invocations
    assert tuple(u.covered for u in uses) == expected
    assert [u.record for u in uses] == [rec.id, rec.id]
    first, second = execute(built, x=x, y=x[::-1].copy())
    np.testing.assert_array_equal(first, ref)
    np.testing.assert_array_equal(second, ref[::-1])
