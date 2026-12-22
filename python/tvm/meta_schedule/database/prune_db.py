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

"""Prune MetaSchedule results independently for each workload and target."""

from collections import defaultdict

from tvm import meta_schedule as ms
from .records import publish, read_records


def top_records(records, k=1, *, across_targets=False):
    """Choose successful records by mean seconds. Keep input order for ties."""
    if type(k) is not int or k <= 0:
        raise ValueError("Top K must be a positive integer.")
    groups = defaultdict(list)
    for record in records:
        if record.mean is not None:
            groups[record.workload if across_targets else record.key].append(record)
    keep = set()
    for group in groups.values():
        keep.update(sorted(group, key=lambda rec: rec.mean)[:k])
    return [r for r in records if r in keep]


def prune_ms_db(in_db, out_db=None, module_equality="structural", append=False):
    """Return one valid best schedule per workload and exported target."""
    if out_db is None:
        out_db = ms.database.MemoryDatabase(module_equality=module_equality)
    prune_ms_db_wrapper(in_db, out_db, module_equality, append)
    return out_db


def prune_ms_db_wrapper(in_arg, out_arg, module_equality="structural", append=False, limit=None):
    records = read_records(in_arg, module_equality, limit)
    return publish(
        top_records(records),
        out_arg,
        inputs=[in_arg],
        count=len(records),
        module_equality=module_equality,
        append=append,
    )


def prune_ms_db_dir(in_db_dir, out_db_dir, module_equality="structural", append=False):
    return prune_ms_db_wrapper(in_db_dir, out_db_dir, module_equality, append)


def prune_ms_db_file(in_db_file, out_db_file, module_equality="structural", append=False):
    return prune_ms_db_wrapper(in_db_file, out_db_file, module_equality, append)


def prune_ms_db_archive(in_db_archive, out_db_archive, module_equality="structural", append=False):
    return prune_ms_db_wrapper(in_db_archive, out_db_archive, module_equality, append)


if __name__ == "__main__":
    import sys
    from tvm.driver.flex.main import main

    sys.exit(main(["db", "prune", *sys.argv[1:]]))
