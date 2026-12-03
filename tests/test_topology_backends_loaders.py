# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (loaders) from former test_topology_backends.py

"""Soft failures of the topology backend loaders."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from sc_neurocore.math import (
    topology,
)
from typing import Never


def test_julia_loader_returns_false_without_juliacall(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without juliacall the Julia loader fails softly."""
    import importlib.util as importlib_util

    monkeypatch.setattr(topology, "_julia_module", None)
    monkeypatch.setattr(
        importlib_util, "find_spec", lambda name: None if name == "juliacall" else None
    )
    assert topology._ensure_julia_loaded() is False


def test_julia_loader_returns_false_for_an_uninitialised_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bridge imported with initialisation disabled has no Julia runtime."""
    import importlib.util as importlib_util

    uninitialised_bridge = SimpleNamespace(CONFIG={"init": False})
    monkeypatch.setattr(topology, "_julia_module", None)
    monkeypatch.setattr(topology, "_HAS_JULIA_TOPOLOGY", False)
    monkeypatch.setitem(sys.modules, "juliacall", uninitialised_bridge)
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name: SimpleNamespace(name=name) if name == "juliacall" else None,
    )
    assert topology._ensure_julia_loaded() is False
    assert topology._julia_module is None
    assert topology._HAS_JULIA_TOPOLOGY is False


def test_julia_loader_uses_an_initialised_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """An initialised bridge loads topology.jl through its Main namespace."""
    import importlib.util as importlib_util

    included: list[str] = []
    accel = SimpleNamespace(name="TopologyAccel")
    main = SimpleNamespace(include=included.append, TopologyAccel=accel)
    initialised_bridge = SimpleNamespace(CONFIG={"init": True}, Main=main)
    monkeypatch.setattr(topology, "_julia_module", None)
    monkeypatch.setattr(topology, "_HAS_JULIA_TOPOLOGY", False)
    monkeypatch.setitem(sys.modules, "juliacall", initialised_bridge)
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name: SimpleNamespace(name=name) if name == "juliacall" else None,
    )
    assert topology._ensure_julia_loaded() is True
    assert topology._julia_module is accel
    assert topology._HAS_JULIA_TOPOLOGY is True
    assert len(included) == 1
    assert included[0].endswith(os.path.join("accel", "julia", "math", "topology.jl"))


def test_parity_module_collects_without_a_julia_runtime() -> None:
    """Collecting the backend parity tests never needs an initialised bridge.

    The run that collects every test without asking for Julia leaves JuliaCall
    uninitialised; the parity module decides its Julia skip at collection time.
    """
    repo_root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key != "SC_NEUROCORE_REQUIRE_JULIA"}
    env["PYTHON_JULIACALL_INIT"] = "no"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_topology_backends_backend_parity.py",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_julia_parity" in result.stdout


def test_julia_loader_returns_false_without_module_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without topology.jl the Julia loader fails softly, even with an initialised bridge."""
    import importlib.util as importlib_util

    monkeypatch.setattr(topology, "_julia_module", None)
    initialised_bridge = SimpleNamespace(CONFIG={"init": True}, Main=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "juliacall", initialised_bridge)
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name: SimpleNamespace(name=name) if name == "juliacall" else None,
    )
    real_isfile = os.path.isfile
    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda p: False if str(p).endswith("topology.jl") else real_isfile(p),
    )
    assert topology._ensure_julia_loaded() is False


@pytest.mark.parametrize(
    "lib_global,ensure_fn",
    [("_go_lib", "_ensure_go_loaded"), ("_mojo_lib", "_ensure_mojo_loaded")],
)
def test_native_loader_returns_false_when_so_absent(
    monkeypatch: pytest.MonkeyPatch, lib_global: str, ensure_fn: str
) -> None:
    """Without the shared object a native loader fails softly."""
    monkeypatch.setattr(topology, lib_global, None)
    real_isfile = os.path.isfile
    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda p: False if str(p).endswith("libtopology.so") else real_isfile(p),
    )
    assert getattr(topology, ensure_fn)() is False


@pytest.mark.parametrize(
    "lib_global,ensure_fn",
    [("_go_lib", "_ensure_go_loaded"), ("_mojo_lib", "_ensure_mojo_loaded")],
)
def test_native_loader_returns_false_on_cdll_oserror(
    monkeypatch: pytest.MonkeyPatch, lib_global: str, ensure_fn: str
) -> None:
    """A broken shared object makes a native loader fail softly."""
    import ctypes

    monkeypatch.setattr(topology, lib_global, None)
    monkeypatch.setattr(os.path, "isfile", lambda p: True)

    def _raise(_path: str) -> Never:
        raise OSError("simulated broken shared object")

    monkeypatch.setattr(ctypes, "CDLL", _raise)
    assert getattr(topology, ensure_fn)() is False


@pytest.mark.parametrize(
    "lib_global,ensure_fn",
    [("_go_lib", "_ensure_go_loaded"), ("_mojo_lib", "_ensure_mojo_loaded")],
)
def test_native_loader_returns_false_when_symbol_missing(
    monkeypatch: pytest.MonkeyPatch, lib_global: str, ensure_fn: str
) -> None:
    """A missing symbol makes a native loader fail softly."""
    import ctypes

    monkeypatch.setattr(topology, lib_global, None)
    monkeypatch.setattr(os.path, "isfile", lambda p: True)

    class _EmptyLib:
        # No ollivier_ricci_curvature_c attribute, and getattr default returns None.
        def __getattr__(self, name: str) -> Never:
            raise AttributeError(name)

    monkeypatch.setattr(ctypes, "CDLL", lambda _path: _EmptyLib())
    assert getattr(topology, ensure_fn)() is False


def test_rust_import_failure_sets_flag_false() -> None:
    """A failed Rust import clears the Rust flag and handle."""
    # Reload the module with a stand-in sc_neurocore_engine that lacks the
    # curvature symbol, driving the import-time AttributeError fallback, then
    # restore the real module state.
    import importlib
    import sys
    import types

    from tests.module_reload import restore_module_namespace, snapshot_module_namespace

    fake = types.ModuleType("sc_neurocore_engine")  # no py_ollivier_ricci_curvature
    had = sys.modules.get("sc_neurocore_engine")
    sys.modules["sc_neurocore_engine"] = fake
    saved_namespace = snapshot_module_namespace(topology)
    try:
        reloaded = importlib.reload(topology)
        assert reloaded._HAS_RUST_TOPOLOGY is False
        assert reloaded._rust_ollivier is None
    finally:
        if had is not None:
            sys.modules["sc_neurocore_engine"] = had
        else:
            sys.modules.pop("sc_neurocore_engine", None)
        restore_module_namespace(topology, saved_namespace)
