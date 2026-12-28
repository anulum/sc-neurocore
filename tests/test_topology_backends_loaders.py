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

import pytest
from sc_neurocore.math import (
    topology,
)
from typing import Never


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
