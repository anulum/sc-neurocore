# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio NIR installation contract

"""Share the NIR prerequisite across Studio startup, routes and workers."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

NIR_CAPABILITY_ID = "studio.nir"
NIR_INSTALL_GUIDANCE = (
    'NIR support is unavailable. Install it with pip install "sc-neurocore[studio]".'
)


class NIRDependencyUnavailable(RuntimeError):
    """The Python NIR runtime could not be imported in this installation."""

    def __init__(self) -> None:
        """Report the remedy for an incomplete Studio installation."""
        super().__init__(NIR_INSTALL_GUIDANCE)

    def to_public_detail(self) -> dict[str, str]:
        """Return the stable refusal without import, runtime or filesystem details."""
        return {"code": "nir_dependency_unavailable", "reason": str(self)}


def require_studio_nir() -> ModuleType:
    """Import the NIR package that every supported Studio installation includes.

    Raises
    ------
    NIRDependencyUnavailable
        The NIR package or an import dependency is missing or unusable.
    """
    try:
        return import_module("nir")
    except ImportError as exc:
        raise NIRDependencyUnavailable() from exc
