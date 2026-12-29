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

"""Invertible, size-preserving NK and KN weight tile permutations."""

import numpy as np

from .schema import Layout


def _check(array, kernel, rank):
    # The IME adapter accepts row strides for A and C only. Its B tile
    # follows exactly the same contiguous NK permutation as the vector tile.
    op = kernel.instruction.op
    if array.ndim != rank or array.dtype != np.dtype(op.rhs) or not array.size:
        raise ValueError(f"expected a nonempty rank-{rank} array of {op.rhs} weights")
    layout = (
        Layout(strides="strided")
        if kernel.implementation.provider in ("ime1_gemm_i8_v1", "x60_panel_v1", "x60_import_v1")
        else Layout()
    )
    if kernel.instruction.layout.rhs_order == "kn" or kernel.instruction.layout.lhs_order == "km":
        from .match import implementation_checks

        if list(implementation_checks(kernel)):
            raise ValueError("invalid broadcast packing contract")
        reduction = array.shape[1] * (array.shape[3] if rank == 4 else 1)
        if op.reduction == "initialize" and not kernel.accepts_reduction(reduction):
            raise ValueError("fresh broadcast weights require exactly one K tile")
        # A KN tile is a sequence of K contiguous output-channel vectors.
        # Keep Relay's [N/n,K/k,n,k] type by using storage tiles of k=1.
        layout = kernel.instruction.layout
        if layout.rhs_order == "kn":
            if array.shape[1] % op.k:
                raise ValueError("expected complete K tiles for KN weights")
            return op.n, 1
    if kernel.instruction.layout != layout:
        raise ValueError("the tile packer requires contiguous NK weights")
    return op.n, op.k


def pack_weight(weight, kernel, *, capacity=None):
    """Tile a logical [N, K] matrix offline. Capacity limits the resulting bytes."""
    weight = np.asarray(weight)
    n, k = _check(weight, kernel, 2)
    rows, cols = weight.shape
    if rows % n or cols % k:
        raise ValueError(f"incomplete {n}x{k} weight tiles")
    if capacity is not None and weight.nbytes > capacity:
        raise ValueError(f"packed weights require {weight.nbytes} bytes of storage")
    tiles = weight.reshape(rows // n, n, cols // k, k)
    return np.ascontiguousarray(tiles.transpose(0, 2, 1, 3))


def unpack_weight(packed, kernel):
    """Recover the logical [N, K] matrix for a reference computation."""
    packed = np.asarray(packed)
    n, k = _check(packed, kernel, 4)
    if packed.shape[2:] != (n, k):
        raise ValueError(f"expected {n}x{k} weight tiles")
    blocks, tiles = packed.shape[:2]
    return np.ascontiguousarray(packed.transpose(0, 2, 1, 3).reshape(blocks * n, tiles * k))
