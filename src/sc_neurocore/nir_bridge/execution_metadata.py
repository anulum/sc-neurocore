# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Execution settings carried by the NIR metadata extension

"""Preserve the timestep and reset convention that NIR primitives do not encode.

The extension is JSON text inside ordinary NIR metadata, so the reference NIR
reader and writer carry it without changes to their graph or file schema.
A file that Studio wrote states its timestep under :data:`STUDIO_METADATA_KEY`;
one written before Studio added the extension states it there only.
:func:`recorded_execution_settings` is the one place that reads either.
Foreign graphs without both retain the historical default settings.
An explicit importer option cannot silently contradict a recorded setting.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

from .refusals import NirRefusal

EXECUTION_METADATA_KEY = "sc_neurocore.execution"
EXECUTION_METADATA_SCHEMA = "sc-neurocore.nir-execution.v1"
STUDIO_METADATA_KEY = "sc_neurocore.studio"
STUDIO_NIR_EXPORT_SCHEMA_VERSION = "sc-neurocore.studio.nir-export.v1"


@dataclass(frozen=True, slots=True)
class ExecutionSettings:
    """Describe one discrete-time network execution convention.

    Parameters
    ----------
    dt : float
        Positive finite timestep in the same time unit as the NIR parameters.
    reset_mode : str
        Immediate reset to the declared reset potential, or threshold subtraction.
    """

    dt: float
    reset_mode: str


def _settings(dt: object, reset_mode: object) -> ExecutionSettings:
    if isinstance(dt, bool) or not isinstance(dt, (int, float)):
        raise NirRefusal("NIR import dt must be a finite number")
    if not math.isfinite(float(dt)):
        raise NirRefusal("NIR import dt must be a finite number")
    if dt <= 0:
        raise NirRefusal("NIR import dt must be positive")
    if not isinstance(reset_mode, str) or reset_mode not in (
        "reset",
        "subtract",
        "snntorch-subtract",
    ):
        raise NirRefusal(
            "NIR import reset_mode must be one of ('reset', 'subtract', 'snntorch-subtract')"
        )
    return ExecutionSettings(float(dt), reset_mode)


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise NirRefusal(f"Duplicate NIR metadata member {key!r}")
        result[key] = value
    return result


def _studio_settings(recorded: object) -> ExecutionSettings:
    """Return the settings of a file that Studio wrote; its neurons reset at once."""
    try:
        document: object = json.loads(recorded) if isinstance(recorded, str) else recorded
    except (ValueError, RecursionError) as exc:
        raise NirRefusal("NIR execution metadata of Studio is not readable JSON") from exc
    if (
        not isinstance(document, Mapping)
        or document.get("schema_version") != STUDIO_NIR_EXPORT_SCHEMA_VERSION
        or "dt" not in document
    ):
        raise NirRefusal("NIR execution metadata of Studio names no timestep this version reads")
    return _settings(document["dt"], "reset")


def recorded_execution_settings(metadata: Mapping[str, object]) -> ExecutionSettings | None:
    """Return the timestep and the reset convention that a graph states itself.

    Parameters
    ----------
    metadata : Mapping[str, object]
        Graph metadata read by the reference NIR library.

    Returns
    -------
    ExecutionSettings | None
        The settings of the execution extension, or else those of the metadata that
        Studio writes. ``None`` when the graph holds neither.

    Raises
    ------
    NirRefusal
        The metadata is no mapping, or the statement it holds cannot be read.
    """
    if not isinstance(metadata, Mapping):
        raise NirRefusal("NIR execution metadata must be a mapping")
    if EXECUTION_METADATA_KEY not in metadata:
        if STUDIO_METADATA_KEY in metadata:
            return _studio_settings(metadata[STUDIO_METADATA_KEY])
        return None
    text = metadata[EXECUTION_METADATA_KEY]
    if not isinstance(text, str):
        raise NirRefusal("NIR execution metadata must be JSON text")
    try:
        document: object = json.loads(text, object_pairs_hook=_unique_members)
    except (ValueError, RecursionError) as exc:
        raise NirRefusal("NIR execution metadata is not readable JSON") from exc
    if not isinstance(document, dict):
        raise NirRefusal("NIR execution metadata must describe an object")
    if document.get("schema_version") != EXECUTION_METADATA_SCHEMA:
        raise NirRefusal("NIR execution metadata uses an unsupported schema")
    if set(document) != {"schema_version", "dt", "reset_mode"}:
        raise NirRefusal("NIR execution metadata has missing or unknown fields")
    return _settings(document["dt"], document["reset_mode"])


def read_execution_settings(
    metadata: Mapping[str, object],
    *,
    dt: float | None = None,
    reset_mode: str | None = None,
) -> ExecutionSettings:
    """Resolve import options against the execution contract in NIR metadata.

    Parameters
    ----------
    metadata : mapping
        Graph metadata read by the reference NIR library.
    dt : float or None
        Requested timestep. A recorded timestep is used when this is absent.
    reset_mode : str or None
        Requested reset convention. A recorded convention is used when absent.

    Returns
    -------
    ExecutionSettings
        Recorded settings, explicit options, or the foreign-graph defaults of
        timestep one and immediate reset to the reset potential.

    Raises
    ------
    NirRefusal
        The recorded contract is malformed, options are invalid, or an option
        contradicts a setting already recorded in the graph.
    """
    recorded = recorded_execution_settings(metadata)
    selected = _settings(
        dt if dt is not None else recorded.dt if recorded is not None else 1.0,
        reset_mode
        if reset_mode is not None
        else recorded.reset_mode
        if recorded is not None
        else "reset",
    )
    if recorded is not None and selected != recorded:
        raise NirRefusal("NIR import options conflict with recorded execution settings")
    return selected


def write_execution_metadata(
    metadata: Mapping[str, object], *, dt: float, reset_mode: str
) -> dict[str, object]:
    """Copy graph metadata and record the current execution settings.

    Parameters
    ----------
    metadata : mapping
        Original metadata, retained independently of the source object.
    dt : float
        Positive finite timestep in the graph's declared time unit.
    reset_mode : str
        Immediate reset to the reset potential, or threshold subtraction.

    Returns
    -------
    dict
        Independent metadata with the versioned execution extension.

    Raises
    ------
    ValueError
        Existing execution metadata is not a recognised contract, or the
        supplied settings are invalid.
    """
    recorded_execution_settings(metadata)
    settings = _settings(dt, reset_mode)
    result = deepcopy(dict(metadata))
    result[EXECUTION_METADATA_KEY] = json.dumps(
        {
            "schema_version": EXECUTION_METADATA_SCHEMA,
            "dt": settings.dt,
            "reset_mode": settings.reset_mode,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return result
