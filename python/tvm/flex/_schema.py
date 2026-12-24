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

"""Immutable, data-only records shared by FLEX workloads and device profiles."""

from collections.abc import Mapping
from dataclasses import MISSING, fields
import json
import math
from types import MappingProxyType
from typing import Tuple, Union, get_args, get_origin


def _encode(obj):
    if isinstance(obj, _Node):
        # Opt-in extension fields must not change existing profile and replay digests.
        return {
            f.name: _encode(getattr(obj, f.name))
            for f in fields(obj)
            if not (f.metadata.get("omit_none") and getattr(obj, f.name) is None)
        }
    if isinstance(obj, Mapping):
        return {k: _encode(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_encode(v) for v in obj]
    return obj


def canonical_json(obj):
    """Use one representation for persistent reports and content identifiers."""
    return json.dumps(_encode(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _convert(value, expected, path):
    """Check declared fields recursively and freeze JSON containers."""
    if expected is object:
        if isinstance(value, Mapping):
            expected = Mapping[str, object]
        elif isinstance(value, (list, tuple)):
            expected = Tuple[object, ...]
        elif type(value) in (str, int, bool, float, type(None)):
            expected = type(value)
        else:
            raise ValueError(f"{path} must be a JSON value")
    origin = get_origin(expected)
    if origin is Union:
        types = get_args(expected)
        if value is None and type(None) in types:
            return None
        options = [item for item in types if item is not type(None)]
        if len(options) == 1:
            return _convert(value, options[0], path)
        if isinstance(value, (tuple, list)):
            for kind in options:
                if get_origin(kind) is tuple:
                    return _convert(value, kind, path)
        if type(value) not in options:
            raise ValueError(f"{path} has an invalid type")
        return value
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path} must be an array")
        element = get_args(expected)[0]
        return tuple(_convert(v, element, f"{path}[{i}]") for i, v in enumerate(value))
    if origin is Mapping:
        if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
            raise ValueError(f"{path} must have string keys")
        item = get_args(expected)[1]
        return MappingProxyType({k: _convert(v, item, f"{path}.{k}") for k, v in value.items()})
    if issubclass(expected, _Node):
        if isinstance(value, expected):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"{path} must be an object")
        names = {f.name for f in fields(expected)}
        unknown = set(value) - names
        if unknown:
            raise ValueError(f"{path} has unknown fields {sorted(unknown)}")
        for f in fields(expected):
            if f.default is MISSING and f.default_factory is MISSING and f.name not in value:
                raise ValueError(f"{path}.{f.name} is required")
        try:
            return expected(**value)
        except ValueError as err:
            raise ValueError(f"{path}.{err}") from err
    if expected is float and type(value) is int:
        value = float(value)
    if type(value) is not expected:
        raise ValueError(f"{path} must be {expected.__name__}")
    if expected is float and not math.isfinite(value):
        raise ValueError(f"{path} must be finite")
    return value


class _Node:
    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, _convert(getattr(self, f.name), f.type, f.name))
        self._check()

    def _check(self):
        pass

    def to_dict(self):
        """Return a detached JSON-compatible copy."""
        return _encode(self)

    def to_json(self):
        return canonical_json(self)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result
