# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Component inventory summary helper (non-regulatory SBOM summary)

"""Lightweight software/hardware component inventory summary.

:func:`generate_sbom` records the live ``sc-neurocore`` package version, the
selected hardware profile, the module name, and optional caller-supplied
dependencies in a lightweight dataclass summary. It explicitly reports
``spec_compliant=False`` because the output is not a schema-validated
CycloneDX or SPDX document or an EU CRA compliance filing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from ..._version import VERSION

SUPPORTED_SBOM_FORMATS: Final[frozenset[str]] = frozenset({"CycloneDX", "SPDX"})
_SUMMARY_SCHEMA_STATUS: Final[str] = "summary_inventory_not_regulatory_sbom"
_SUMMARY_NOTICE: Final[str] = (
    "Lightweight internal component inventory summary; not a schema-validated "
    "CycloneDX/SPDX document or EU CRA regulatory filing."
)


@dataclass(frozen=True)
class SBOM:
    """Lightweight software/hardware component inventory summary.

    Attributes
    ----------
    format : str
        Requested target taxonomy label (``"CycloneDX"`` or ``"SPDX"``).
    components : list of dict
        Component entries describing ``sc-neurocore``, the target hardware
        profile, the compiled module, and any explicit dependencies.
    total_components : int
        Number of entries in ``components``.
    spec_compliant : bool
        Always ``False`` because this dataclass is an internal summary rather
        than a schema-validated CycloneDX or SPDX document.
    schema_status : str
        Always ``"summary_inventory_not_regulatory_sbom"``.
    notice : str
        Plain-English disclosure of the non-regulatory summary scope.
    """

    format: str
    components: list[dict[str, Any]]
    total_components: int
    spec_compliant: bool = False
    schema_status: str = _SUMMARY_SCHEMA_STATUS
    notice: str = _SUMMARY_NOTICE


def generate_sbom(
    module_name: str,
    profile_name: str,
    *,
    dependencies: Mapping[str, str] | None = None,
    sbom_format: str = "CycloneDX",
) -> SBOM:
    """Generate a lightweight component inventory summary for a compiled module.

    Reads the live package version from ``sc_neurocore._version.VERSION`` and
    marks the result ``spec_compliant=False`` so callers never mistake this
    summary for a schema-validated CycloneDX/SPDX regulatory filing.

    Parameters
    ----------
    module_name : str
        Compiled module identifier.
    profile_name : str
        Hardware profile name resolved via :func:`sc_neurocore.compiler.platforms.get_profile`.
    dependencies : mapping of str to str, optional
        Additional ``name -> version`` library dependencies to include.
    sbom_format : str, default="CycloneDX"
        Target format label; must be ``"CycloneDX"`` or ``"SPDX"``.

    Returns
    -------
    SBOM
        Lightweight component inventory summary with live package version and
        ``spec_compliant=False``.

    Raises
    ------
    ValueError
        If ``sbom_format`` is not ``"CycloneDX"`` or ``"SPDX"``.
    """
    if sbom_format not in SUPPORTED_SBOM_FORMATS:
        raise ValueError(
            f"Unsupported sbom_format {sbom_format!r}; "
            f"expected one of {sorted(SUPPORTED_SBOM_FORMATS)!r}"
        )

    from ..platforms import get_profile

    profile = get_profile(profile_name)

    components: list[dict[str, Any]] = [
        {
            "type": "library",
            "name": "sc-neurocore",
            "version": VERSION,
            "license": "AGPL-3.0-or-later",
        },
        {
            "type": "hardware",
            "name": profile_name,
            "vendor": profile.vendor,
            "family": profile.family,
        },
        {"type": "module", "name": module_name, "target": profile_name},
    ]
    if dependencies:
        for name, version in dependencies.items():
            components.append({"type": "library", "name": name, "version": version})

    return SBOM(
        format=sbom_format,
        components=components,
        total_components=len(components),
        spec_compliant=False,
        schema_status=_SUMMARY_SCHEMA_STATUS,
        notice=_SUMMARY_NOTICE,
    )
