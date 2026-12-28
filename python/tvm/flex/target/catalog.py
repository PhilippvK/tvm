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

"""Version 2 profile extension for local and self-contained intrinsic catalogs."""

from dataclasses import dataclass, replace
from pathlib import Path

from .._schema import _convert
from ..intrin import Catalog, builtin_catalog, load_catalog
from .model import Profile


@dataclass(frozen=True)
class CatalogProfile(Profile):
    """The embedded manifest is data only. Loading a snapshot never reopens a path."""

    FORMAT = 2
    version: int = FORMAT
    catalog: Catalog = Catalog()


def read_profile(raw, base_dir):
    """Allow relative manifest references only at the profile file boundary."""
    source = raw.get("catalog")
    if isinstance(source, str):
        path = Path(source)
        if base_dir is None or path.is_absolute() or path.suffix != ".json" or "://" in source:
            raise ValueError("version 2 catalog must be embedded or a relative JSON file")
        raw["catalog"] = load_catalog(Path(base_dir) / path)
    elif not isinstance(source, dict) or "version" not in source:
        raise ValueError("profile version 2 requires a versioned catalog")
    return _convert(raw, CatalogProfile, "profile")


def select_catalog(profile, families):
    """Freeze the definitions of the requested families, excluding unrelated entries."""
    if isinstance(profile, CatalogProfile):
        source = profile.catalog
    else:
        source = builtin_catalog()
    chosen = Catalog(
        tuple(e for e in source.entries if e.family in families),
        transforms=tuple(e for e in source.transforms or () if e.family in families),
        residuals=tuple(e for e in source.residuals or () if e.family in families),
    )
    if isinstance(profile, CatalogProfile):
        return replace(profile, catalog=chosen)
    if not chosen.entries and not chosen.residuals:
        return profile
    return CatalogProfile(**{**profile.to_dict(), "version": 2, "catalog": chosen})
