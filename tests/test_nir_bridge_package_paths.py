# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the NIR bridge package entry points reach every path

"""The NIR bridge package entry points with and without the optional NIR library.

``nir_bridge/__init__.py`` is measured by the main coverage union. Its NIR import is
guarded, so each test loads a fresh copy of the package file with the parser and exporter
either refused or replaced by recording stand-ins, and the result does not depend on
whether the ``nir`` extra is installed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest

import sc_neurocore.nir_bridge as installed_package

PACKAGE = "sc_neurocore.nir_bridge"


def _fresh_package(monkeypatch: pytest.MonkeyPatch, **submodules: ModuleType | None) -> Any:
    """Load the package file again with the given submodules in place.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores ``sys.modules`` after the test.
    **submodules : ModuleType or None
        Stand-ins by submodule name; ``None`` makes importing that submodule fail.

    Returns
    -------
    module
        The freshly executed package module.
    """
    for name, module in submodules.items():
        monkeypatch.setitem(sys.modules, f"{PACKAGE}.{name}", module)
    path = Path(installed_package.__file__)
    spec = importlib.util.spec_from_file_location(
        PACKAGE, path, submodule_search_locations=[str(path.parent)]
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, PACKAGE, package)
    spec.loader.exec_module(package)
    return package


def _recording_module(name: str, **functions: Any) -> ModuleType:
    """Build a stand-in module whose attributes are the given objects.

    Parameters
    ----------
    name : str
        Submodule name below the package.
    **functions : object
        Attributes of the stand-in.

    Returns
    -------
    ModuleType
        The stand-in module.
    """
    module = ModuleType(f"{PACKAGE}.{name}")
    for attribute, value in functions.items():
        setattr(module, attribute, value)
    return module


class _Network:
    """Stand-in for the executable network class."""


def _parser_and_exporter() -> tuple[ModuleType, ModuleType, list[tuple[str, Any, Any]]]:
    """Return a parser and an exporter stand-in that record every call.

    Returns
    -------
    tuple
        The parser module, the exporter module and the shared call record.
    """
    calls: list[tuple[str, Any, Any]] = []

    def from_nir(source: Any, dt: Any = None, reset_mode: Any = None) -> str:
        calls.append(("from_nir", source, (dt, reset_mode)))
        return "network"

    def to_nir(network: Any, path: Any = None) -> str:
        calls.append(("to_nir", network, path))
        return "graph"

    parser = _recording_module("parser", SCNetwork=_Network, from_nir=from_nir)
    exporter = _recording_module("export", to_nir=to_nir)
    return parser, exporter, calls


def test_without_the_nir_library_both_directions_raise_the_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed parser import is kept and raised by ``from_nir`` and ``to_nir``."""
    package = _fresh_package(monkeypatch, parser=None)

    assert isinstance(package._NIR_IMPORT_ERROR, ImportError)
    assert package.SCNetwork is None
    assert package.SCNNetwork is None
    with pytest.raises(ImportError) as reading:
        package.from_nir("model.nir")
    assert reading.value is package._NIR_IMPORT_ERROR
    with pytest.raises(ImportError) as writing:
        package.to_nir(object())
    assert writing.value is package._NIR_IMPORT_ERROR


def test_with_the_nir_library_both_directions_delegate_their_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parser and exporter receive every argument unchanged."""
    parser, exporter, calls = _parser_and_exporter()
    package = _fresh_package(monkeypatch, parser=parser, export=exporter)

    assert package._NIR_IMPORT_ERROR is None
    assert package.SCNetwork is _Network
    assert package.SCNNetwork is _Network
    assert package.from_nir("graph.nir", dt=0.5, reset_mode="zero") == "network"
    network = object()
    assert package.to_nir(network, path="out.nir") == "graph"
    assert calls == [
        ("from_nir", "graph.nir", (0.5, "zero")),
        ("to_nir", network, "out.nir"),
    ]


def test_a_missing_implementation_without_a_recorded_error_is_still_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no recorded import error, an absent implementation raises a plain ImportError."""
    parser, exporter, _ = _parser_and_exporter()
    package = _fresh_package(monkeypatch, parser=parser, export=exporter)
    monkeypatch.setattr(package, "_from_nir_impl", None)
    monkeypatch.setattr(package, "_to_nir_impl", None)

    with pytest.raises(ImportError, match="NIR import failed"):
        package.from_nir("graph.nir")
    with pytest.raises(ImportError, match="NIR import failed"):
        package.to_nir(object())


def test_the_snntorch_entry_points_call_the_bridge_with_their_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The snnTorch import and export pass every argument to the bridge module."""
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def from_snntorch(*args: Any, **kwargs: Any) -> str:
        calls.append(("from_snntorch", args, kwargs))
        return "imported"

    def to_snntorch(*args: Any, **kwargs: Any) -> str:
        calls.append(("to_snntorch", args, kwargs))
        return "exported"

    bridge = _recording_module(
        "snntorch_bridge", from_snntorch=from_snntorch, to_snntorch=to_snntorch
    )
    package = _fresh_package(monkeypatch, snntorch_bridge=bridge)
    model, sample, network, contract = object(), object(), object(), object()

    assert package.from_snntorch(model, sample, dt=2e-4, scnir=contract) == "imported"
    assert package.to_snntorch(network, scnir=contract) == "exported"
    assert calls == [
        ("from_snntorch", (model, sample), {"dt": 2e-4, "scnir": contract}),
        ("to_snntorch", (network,), {"scnir": contract}),
    ]


def test_the_installed_package_is_restored_after_a_fresh_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh load only lasts for the test that made it."""
    with monkeypatch.context() as scoped:
        fresh = _fresh_package(scoped, parser=None)
        assert sys.modules[PACKAGE] is fresh
    assert sys.modules[PACKAGE] is installed_package
