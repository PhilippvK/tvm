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

"""Offline, lossless weight candidates and small reference codecs for checking byte costs.

All encodings share the tensor descriptor (shape, dtype) and use row-major,
little-endian data. No production transform or kernel is selected here.
"""

from dataclasses import dataclass
import hashlib
import math
import struct
from typing import Tuple

import numpy as np

from .._schema import canonical_json
from .schema import Candidate, WeightAnalysis


def _array(values):
    array = np.asarray(values)
    if array.dtype.kind not in "fiub":
        raise ValueError(f"Unsupported constant dtype {array.dtype}")
    return array.astype(array.dtype.newbyteorder("<"), order="C", copy=False)


def constant_id(values):
    """Fingerprint the complete logical tensor, including the raw IEEE bit patterns."""
    array = _array(values)
    header = canonical_json({"dtype": array.dtype.name, "shape": array.shape})
    digest = hashlib.sha256(header.encode())
    digest.update(array.tobytes())
    return "c-" + digest.hexdigest()


def _bits(array):
    return array.view(f"<u{array.itemsize}")


def _broadcast(array, zeros, axes):
    if not axes:
        return zeros.reshape(())
    dims = tuple(array.shape[i] for i in axes)
    if math.prod(dims) != zeros.size:
        raise ValueError("zero_point length disagrees with axis")
    shape = dims + (1,) * (array.ndim - len(axes))
    return np.moveaxis(zeros.reshape(shape), range(len(axes)), axes)


def _fill(array, zero_point, axis):
    """Return a broadcastable zero and the bytes needed to reconstruct it."""
    if zero_point is None:
        return None, b""
    zp = np.asarray(zero_point)
    if zp.ndim > 1 or not zp.size or zp.dtype.kind not in "iu":
        raise ValueError("zero_point must be an integer scalar or vector")
    if array.dtype.kind in "iu":
        info = np.iinfo(array.dtype)
        if int(zp.min()) < info.min or int(zp.max()) > info.max:
            raise ValueError("zero_point is out of range")
    elif np.any(zp):
        raise ValueError("zero_point is only meaningful for integral storage")
    if zp.size == 1:
        axes, tag = (), bytes([255])
    else:
        axes = axis if isinstance(axis, tuple) else (axis,)
        if (
            not axes
            or len(set(axes)) != len(axes)
            or not all(isinstance(i, int) and 0 <= i < array.ndim for i in axes)
        ):
            raise ValueError("Invalid zero_point axis")
        tag = bytes(axes) if len(axes) == 1 else bytes([254, len(axes), *axes])
    zeros = zp.astype(array.dtype)
    return _broadcast(array, zeros, axes), tag + zeros.tobytes() if np.any(zeros) else b""


def _cost(name, raw_bytes, values=0, bits=0, metadata=0, reason=""):
    indices = (bits + 7) // 8
    eligible = not reason
    if eligible and values + indices + metadata >= raw_bytes:
        reason = "No storage saving over the original tensor"
    return Candidate(name, eligible, values, indices, metadata, (-bits) % 8, reason)


def analyze_weights(values, *, zero_point=0, axis=None):
    """Estimate three lossless representations without actually packing the data.

    Eligibility expresses exact reconstruction. A nonempty reason also flags
    representations with no net saving. A dynamic zero point disables omission
    of real zeros, but it does not prevent exact storage of the raw codes.
    """
    array = _array(values)
    n, size = array.size, array.nbytes
    low = high = None
    if n and np.isfinite(array).all():
        low, high = float(array.min()), float(array.max())
    unique = np.unique(_bits(array)).size
    if array.dtype != np.int8 or (n and (low < -8 or high > 7)):
        int4 = _cost("int4", size, reason="Requires signed int8 codes in [-8, 7]")
    else:
        int4 = Candidate(
            "int4",
            True,
            (n + 1) // 2,
            0,
            0,
            4 * (n % 2),
            "No storage saving over the original tensor" if n < 2 else "",
        )
    if unique >= 1 << 32:
        clusters = _cost("clustered", size, reason="Too many entries for a uint32 count")
    else:
        clusters = _cost(
            "clustered", size, unique * array.itemsize, n * max(0, unique - 1).bit_length(), 4
        )
    fill, meta = _fill(array, zero_point, axis)
    if fill is None:
        real_zeros = None
        bitmap = _cost("bitmap", size, reason="Unknown zero_point")
    else:
        real_zeros = int(np.count_nonzero(array == fill))
        # Signed zero and distinct NaN payloads must survive reconstruction.
        stored = int(np.count_nonzero(_bits(array) != _bits(fill)))
        bitmap = _cost("bitmap", size, stored * array.itemsize, n, len(meta))
    return WeightAnalysis(
        n,
        size,
        unique,
        n - int(np.count_nonzero(array)),
        real_zeros,
        low,
        high,
        (int4, clusters, bitmap),
    )


@dataclass(frozen=True)
class _Packed:
    encoding: str
    shape: Tuple[int, ...]
    dtype: str
    values: bytes
    indices: bytes = b""
    metadata: bytes = b""


def pack_weights(values, encoding, *, zero_point=0, axis=None):
    """Reference encoder for tests and experiments on small tensors."""
    data = _array(values)
    analysis = analyze_weights(data, zero_point=zero_point, axis=axis)
    choice = next((c for c in analysis.candidates if c.encoding == encoding), None)
    if choice is None:
        raise ValueError(f"Unknown encoding {encoding!r}")
    if not choice.eligible:
        raise ValueError(choice.reason)
    header = encoding, data.shape, data.dtype.str
    if encoding == "int4":
        codes = data.ravel().view("uint8") & 15
        pairs = codes[::2].copy()
        pairs[: data.size // 2] |= codes[1::2] << 4
        return _Packed(*header, pairs.tobytes())
    if encoding == "clustered":
        table, indices = np.unique(_bits(data).ravel(), return_inverse=True)
        width = max(0, table.size - 1).bit_length()
        bits = (indices[:, None] >> np.arange(width)) & 1
        return _Packed(
            *header,
            table.tobytes(),
            np.packbits(bits, bitorder="little").tobytes(),
            struct.pack("<I", table.size),
        )
    fill, meta = _fill(data, zero_point, axis)
    keep = _bits(data) != _bits(fill)
    return _Packed(
        *header, data[keep].tobytes(), np.packbits(keep, bitorder="little").tobytes(), meta
    )


def unpack_weights(packed):
    """Inverse of pack_weights on trusted, in-memory reference results."""
    n = math.prod(packed.shape)
    dtype = np.dtype(packed.dtype)
    if packed.encoding == "int4":
        pairs = np.frombuffer(packed.values, "uint8")
        codes = np.empty(2 * pairs.size, "int8")
        codes[::2], codes[1::2] = pairs & 15, pairs >> 4
        return ((codes[:n] ^ 8) - 8).reshape(packed.shape)
    values = np.frombuffer(packed.values, dtype)
    bits = np.unpackbits(np.frombuffer(packed.indices, "uint8"), bitorder="little")
    if packed.encoding == "clustered":
        (count,) = struct.unpack("<I", packed.metadata)
        width = max(0, count - 1).bit_length()
        codes = bits[: n * width].reshape(n, width) @ (1 << np.arange(width))
        return values[codes].reshape(packed.shape)
    output = np.zeros(packed.shape, dtype=dtype)
    if packed.metadata:
        tag = packed.metadata[0]
        if tag == 254:
            end = 2 + packed.metadata[1]
            axes = tuple(packed.metadata[2:end])
        else:
            end, axes = 1, () if tag == 255 else (tag,)
        output[...] = _broadcast(output, np.frombuffer(packed.metadata[end:], dtype), axes)
    output.ravel()[bits[:n].astype(bool)] = values
    return output
