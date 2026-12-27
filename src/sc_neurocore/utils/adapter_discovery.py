# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Discovery of adapter classes in installed packages

"""Find adapter classes in installed packages and register them.

The registry of adapters stores classes, not functions. The import functions for files of other
programs therefore stand in the thin classes of :mod:`sc_neurocore.adapters.importers`. A package of
somebody else announces a class of its own in the entry-point group ``sc_neurocore.adapters``.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from typing import Final
import warnings

from .registry import registry

ADAPTER_ENTRY_POINT_GROUP: Final = "sc_neurocore.adapters"
"""Python packaging entry-point group used for adapter plugin discovery."""

FIRST_PARTY_ADAPTERS: Final[dict[str, str]] = {
    "neuroml": "sc_neurocore.adapters.importers:NeuroMLImporter",
    "sonata": "sc_neurocore.adapters.importers:SONATAImporter",
    "spikeinterface": "sc_neurocore.adapters.importers:SpikeInterfaceImporter",
    "holonomic_dna_storage": "sc_neurocore.adapters.holonomic.dna_storage:DNAEncoder",
    "holonomic_grn": "sc_neurocore.adapters.holonomic.grn:GeneticRegulatoryLayer",
    "holonomic_neuromodulation": (
        "sc_neurocore.adapters.holonomic.neuromodulation:NeuromodulatorSystem"
    ),
}
"""Built-in adapter entry-point targets mirrored in ``pyproject.toml``."""


def _register_adapter(name: str, adapter_type: object) -> type:
    """Return the class as registered, or refuse what is no class or has a name that is taken."""
    if not isinstance(adapter_type, type):
        raise TypeError(f"{adapter_type!r} is not a class")
    if name not in registry.list("adapter"):
        registry.register("adapter", name)(adapter_type)
    elif registry.get("adapter", name) is not adapter_type:
        raise ValueError(f"another class is registered as {name!r}")
    return adapter_type


def discover_adapters(
    *,
    include_first_party: bool = True,
    include_entry_points: bool = True,
) -> dict[str, type]:
    """Find adapter classes and register them.

    A class of an installed package that cannot be imported, that is no class or whose name is
    taken is left out, and a ``RuntimeWarning`` names the package and the reason. The other
    adapters are found all the same. Calling the function again changes nothing.

    Parameters
    ----------
    include_first_party : bool, default=True
        Register the classes of :data:`FIRST_PARTY_ADAPTERS`. A source checkout has them this way
        without being installed.
    include_entry_points : bool, default=True
        Load the classes that installed packages announce in :data:`ADAPTER_ENTRY_POINT_GROUP`.

    Returns
    -------
    dict[str, type]
        Classes that were found by the name under which they are registered.
    """
    found: dict[str, type] = {}

    if include_first_party:
        importlib.import_module("sc_neurocore.adapters.holonomic")
        for name, target in FIRST_PARTY_ADAPTERS.items():
            module, _, attribute = target.partition(":")
            adapter_type = getattr(importlib.import_module(module), attribute)
            found[name] = _register_adapter(name, adapter_type)

    if include_entry_points:
        for point in importlib.metadata.entry_points(group=ADAPTER_ENTRY_POINT_GROUP):
            try:
                found[point.name] = _register_adapter(point.name, point.load())
            except Exception as error:  # the import runs code of somebody else
                package = point.dist.name if point.dist is not None else "an unknown package"
                warnings.warn(
                    f"adapter {point.name!r} of {package} is left out: "
                    f"{type(error).__name__}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    return found
