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

"""Explicit trusted leaf libraries. A target never imports or evaluates code.

The embedding application installs the bodies it trusts in each process.
Entries in the serialized profile are data only. The identity covers both
the implementation and the contract. Renaming a public ID or changing its
priority does not grant permission to change shapes, the ABI or constraints.
"""

from dataclasses import replace
from hashlib import sha256
from threading import RLock

from .schema import Kernel, Layout, Transform


_bodies = {}
_lock = RLock()


def orientation(entry):
    """Recognize the two supported broadcast index maps and the scalar dot."""
    op = entry.instruction.op
    layout = entry.instruction.layout
    abi = entry.abi
    if (
        (op.lhs, op.rhs, op.accumulator) != ("int8", "int8", "int32")
        or entry.instruction.lane_dtype is not None
        or abi.order != ("a", "b", "acc")
    ):
        raise ValueError("expected a signed INT8 contraction with the standard argument order")
    if (
        op.kind == "dot"
        and op.reduction == "update"
        and abi.passing == "value"
        and layout == Layout()
    ):
        return None
    if abi.passing == "pointer":
        if op.kind == "multi_dot" and layout == Layout(rhs_order="kn"):
            return "channels"
        if op.kind == "gemv" and op.m > 1 and layout == Layout(lhs_order="km"):
            return "positions"
    raise ValueError("unsupported physical map or accumulator ABI")


def _shape(entry):
    if not isinstance(entry, Kernel):
        if not isinstance(entry, Transform):
            raise TypeError("expected a kernel or transform")
        return
    leaf = entry.leaf
    if leaf is None:
        raise ValueError("expected an external leaf")
    if entry.native:
        from .native import check_shape

        check_shape(entry)
        return
    axis = orientation(entry)
    op = entry.instruction.op
    if entry.implementation.mode != ("pair" if axis else "kernel"):
        raise ValueError("incompatible generator mode")
    if axis and (leaf.extent == "physical" or leaf.granule != 1):
        raise ValueError("a broadcast tile consumes the logical reduction")
    if not axis and leaf.extent == "logical":
        raise ValueError("a dot consumes a physical reduction")
    if not leaf.minimum <= op.k <= leaf.maximum:
        raise ValueError("reduction outside declared bounds")
    if leaf.extent == "fixed" and not axis and leaf.granule % op.k:
        raise ValueError("dot must cover the padded reduction granule")
    loop = entry.options.loop
    if bool(loop) != bool(leaf.step):
        raise ValueError("loop parameters and reduction step disagree")
    if loop:
        count = (op.k - leaf.prefix) // leaf.step
        if count < 1 or loop.limit is not None and count > loop.limit:
            raise ValueError("unavailable reduction loop count")


def _contract(entry):
    if isinstance(entry, Transform):
        return replace(entry, identity="", priority=0, id="transform")
    if entry.native:
        return replace(entry, id="kernel", priority=0, leaf=replace(entry.leaf, identity=""))
    # Normalize only the axes the installed generator explicitly permits.
    op = entry.instruction.op
    if entry.leaf.extent != "fixed":
        op = replace(op, k=entry.leaf.minimum)
    return replace(
        entry,
        id="kernel",
        priority=0,
        leaf=replace(entry.leaf, identity=""),
        instruction=replace(entry.instruction, op=op),
        options=replace(entry.options, inline="default"),
    )


def bind(entry, generator, *, source):
    """Install a trusted generator and return its data-only declaration.

    source is the defining source bundle including any dependencies and
    parameters outside the descriptor. No code is generated or registered
    with TIR until the corresponding leaf is requested.
    """
    if not callable(generator) or not isinstance(source, bytes) or not source:
        raise ValueError("a trusted generator and its nonempty source bundle are required")
    _shape(entry)
    if isinstance(entry, Kernel) and entry.native:
        from .native import check_code

        check_code(entry, generator)
    descriptor = _contract(entry)
    identity = sha256(b"flex.c_leaf.v1\0" + bytes.fromhex(descriptor.digest) + source).hexdigest()
    with _lock:
        _bodies.setdefault(identity, (descriptor, generator))
    if isinstance(entry, Transform):
        return replace(entry, identity=identity)
    return replace(entry, leaf=replace(entry.leaf, identity=identity))


def _resolve(entry):
    _shape(entry)
    identity = entry.identity if isinstance(entry, Transform) else entry.leaf.identity
    with _lock:
        pair = _bodies.get(identity)
    if pair is None or pair[0] != _contract(entry):
        raise ValueError(f"{entry.id}: missing or mismatched trusted leaf contract")
    return pair[1]


def validate(entry):
    """Reject missing libraries and altered contracts before generating code."""
    _resolve(entry)


def body(entry):
    """Generate body statements for the standard typed C wrapper."""
    return _resolve(entry)(entry)


def helper(stage, pad):
    """A transform returns shared definitions and its own C implementation."""
    common, source = _resolve(stage)(stage, pad)
    if (
        not isinstance(common, str)
        or not isinstance(source, str)
        or stage.function(pad) not in source
    ):
        raise ValueError("missing transform symbol")
    if stage.scatter and stage.scatter not in source:
        raise ValueError("missing scatter symbol")
    return common, source


def machine_matches(machine, state):
    """Check optional ABI and deployment constraints without interpreting a vendor ID."""
    core = state.profile.core
    isa = core.isa
    if any(
        want and want != have
        for want, have in (
            (machine.arch, isa.arch),
            (machine.xlen, isa.xlen),
            (machine.endian, isa.endian),
            (machine.core, core.name),
            (machine.triple, state.options.get("mtriple")),
        )
    ):
        return False
    if machine.workers and state.threads not in machine.workers:
        return False
    if machine.pinned and state.threads != 1:
        return (
            state.runtime.threading == "external"
            and state.runtime.affinity
            and core.cpu_ids == machine.pinned
            and core.count == state.threads == len(machine.pinned)
        )
    return True


def specialize(entry, reduction):
    """Bind K for a declared generator, preserving fixed tiles verbatim."""
    if entry.leaf is None or entry.leaf.extent == "fixed":
        return entry
    op = replace(entry.instruction.op, k=reduction)
    result = replace(
        entry, id=f"{entry.id}_k{reduction}", instruction=replace(entry.instruction, op=op)
    )
    validate(result)
    return result
