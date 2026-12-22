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

"""Merge local MetaSchedule databases with explicit source precedence."""

from tvm import meta_schedule as ms

from .records import publish, read_records


def merge_ms_dbs(in_dbs, ordered=False):
    """Return TVM's native union for programmatic queries."""
    factory = ms.database.OrderedUnionDatabase if ordered else ms.database.UnionDatabase
    return factory(*in_dbs)


def merge_ms_dbs_wrapper(
    in_args, out_arg, module_equality="structural", append=False, limit=None, ordered=False
):
    """Materialize a union. Ordered mode prefers the first input with a success.

    For a workload and target with no valid measurement in any database,
    preserve diagnostics from the first input containing that key.
    """
    sources = list(in_args)
    if not sources:
        raise ValueError("Merge requires at least one input.")
    pool = ms.database.MemoryDatabase(module_equality=module_equality)
    batches = [read_records(source, module_equality, limit, pool=pool) for source in sources]
    count = sum(map(len, batches))
    if ordered:
        first, successful = {}, {}
        for idx, batch in enumerate(batches):
            for record in batch:
                first.setdefault(record.key, idx)
                if record.mean is not None:
                    successful.setdefault(record.key, idx)
        first.update(successful)
        records = [r for i, batch in enumerate(batches) for r in batch if first[r.key] == i]
    else:
        records = [r for batch in batches for r in batch]
    return publish(
        records,
        out_arg,
        inputs=sources,
        count=count,
        module_equality=module_equality,
        append=append,
    )


if __name__ == "__main__":
    import sys
    from tvm.driver.flex.main import main

    sys.exit(main(["db", "merge", *sys.argv[1:]]))
