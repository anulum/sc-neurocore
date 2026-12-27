# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Focused accelerator model and language-facade coverage

"""Close remaining accelerator model, loader, and language-facade branches."""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
import inspect
import math
import sys
from types import ModuleType
from typing import cast

import numpy.typing as npt
import pytest

from sc_neurocore.accel import (
    adaptive_threshold_if,
    coba_lif,
    gpu_backend,
    iqif,
    mcculloch_pitts,
    resonate_and_fire,
)
from sc_neurocore.accel.go import alpha as go_alpha
from sc_neurocore.accel.mojo import alpha as mojo_alpha


@pytest.mark.parametrize(
    ("module_name", "engine_field"),
    [
        ("sc_neurocore.accel.coba_lif", "_engine_coba_simulate"),
    ],
)
def test_model_accelerator_import_falls_back_without_rust_engine(
    monkeypatch: pytest.MonkeyPatch, module_name: str, engine_field: str
) -> None:
    """Import-time Rust absence leaves a deterministic unavailable marker."""
    original_import = importlib.import_module
    module = original_import(module_name)

    def import_without_engine(name: str, package: str | None = None) -> ModuleType:
        if name == "sc_neurocore_engine":
            raise ImportError("engine unavailable")
        return original_import(name, package)

    monkeypatch.setattr(importlib, "import_module", import_without_engine)
    module = importlib.reload(sys.modules[module.__name__])

    assert module._HAS_RUST is False
    assert getattr(module, engine_field) is None
    monkeypatch.undo()
    importlib.reload(module)


def test_coba_loaders_fail_closed_at_every_external_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """COBA Julia, Go, and Mojo discovery never exposes partial runtimes."""
    monkeypatch.setattr(coba_lif, "_julia_module", None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert coba_lif.ensure_julia_loaded() is False
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(os.path, "isfile", lambda _path: False)
    assert coba_lif.ensure_julia_loaded() is False
    monkeypatch.setattr(os.path, "isfile", lambda _path: True)

    def fail_import(_name: str) -> ModuleType:
        raise RuntimeError("Julia load failed")

    monkeypatch.setattr(importlib, "import_module", fail_import)
    assert coba_lif.ensure_julia_loaded() is False
    assert coba_lif._configure_c_library(object(), "missing", mojo=False) is None

    for state_name, loader_name in (
        ("_go_lib", "ensure_go_loaded"),
        ("_mojo_lib", "ensure_mojo_loaded"),
    ):
        monkeypatch.setattr(coba_lif, state_name, None)
        monkeypatch.setattr(os.path, "isfile", lambda _path: False)
        assert getattr(coba_lif, loader_name)() is False
        monkeypatch.setattr(os.path, "isfile", lambda _path: True)

        def fail_cdll(_path: str) -> object:
            raise OSError("shared object rejected")

        monkeypatch.setattr(ctypes, "CDLL", fail_cdll)
        assert getattr(coba_lif, loader_name)() is False


@pytest.mark.parametrize(
    ("module", "function_name", "state_name"),
    [
        *[
            (coba_lif, function_name, state_name)
            for function_name, state_name in (
                ("simulate_rust", "_engine_coba_simulate"),
                ("simulate_julia", "_julia_module"),
                ("simulate_go", "_go_lib"),
                ("simulate_mojo", "_mojo_lib"),
            )
        ],
        *[
            (iqif, function_name, state_name)
            for function_name, state_name in (
                ("simulate_rust", "_engine_simulate"),
                ("simulate_julia", "_julia_module"),
                ("simulate_go", "_go_lib"),
                ("simulate_mojo", "_mojo_lib"),
            )
        ],
        *[
            (mcculloch_pitts, function_name, state_name)
            for function_name, state_name in (
                ("evaluate_rust", "_engine_evaluate"),
                ("evaluate_julia", "_julia_module"),
                ("evaluate_go", "_go_lib"),
                ("evaluate_mojo", "_mojo_lib"),
            )
        ],
    ],
)
def test_remaining_native_facades_reject_unavailable_backends(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    function_name: str,
    state_name: str,
) -> None:
    """Direct model facades check availability before touching arguments."""
    monkeypatch.setattr(module, state_name, None)
    function = getattr(module, function_name)
    arguments = [0 for _ in inspect.signature(function).parameters]

    with pytest.raises(RuntimeError, match="unavailable"):
        function(*arguments)


def test_model_backend_inventory_handles_unknown_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name that is no backend is not available."""

    def fail_import(_name: str) -> ModuleType:
        raise ImportError("missing")

    monkeypatch.setattr(importlib, "import_module", fail_import)
    assert iqif.backend_available("unknown") is False
    assert mcculloch_pitts.backend_available("unknown") is False


def test_adaptive_and_resonate_receipts_reject_nonfinite_and_missing_finals() -> None:
    """Trace receipts require finite final state and an explicit spike count."""
    adaptive = {
        "v": [],
        "theta": [],
        "spikes": [],
        "v_final": math.nan,
        "theta_final": 0.0,
        "spike_count": 0,
    }
    with pytest.raises(FloatingPointError, match="non-finite v_final"):
        adaptive_threshold_if.normalise_result(
            adaptive,
            n_steps=0,
            initial=(0.0, 0.0),
            v_reset=0.0,
            theta_rest=0.0,
            delta_theta=0.0,
            tau_theta=1.0,
            dt=0.1,
        )
    adaptive["v_final"] = 0.0
    adaptive.pop("spike_count")
    with pytest.raises(FloatingPointError, match="invalid spike_count"):
        adaptive_threshold_if.normalise_result(
            adaptive,
            n_steps=0,
            initial=(0.0, 0.0),
            v_reset=0.0,
            theta_rest=0.0,
            delta_theta=0.0,
            tau_theta=1.0,
            dt=0.1,
        )

    resonate = {
        "x": [],
        "y": [],
        "spikes": [],
        "x_final": math.nan,
        "y_final": 0.0,
        "spike_count": 0,
    }
    with pytest.raises(FloatingPointError, match="non-finite x_final"):
        resonate_and_fire.normalise_result(resonate, n_steps=0, initial=(0.0, 0.0), threshold=1.0)
    resonate["x_final"] = 0.0
    resonate.pop("spike_count")
    with pytest.raises(FloatingPointError, match="invalid spike_count"):
        resonate_and_fire.normalise_result(resonate, n_steps=0, initial=(0.0, 0.0), threshold=1.0)


@pytest.mark.parametrize(
    ("trace", "spikes", "final_v", "match"),
    [
        ([object()], 0, 0, "non-numeric"),
        ([0], 0, True, "invalid final voltage"),
        ([0], object(), 0, "invalid spike count"),
        ([0], 2, 0, "invalid spike count"),
    ],
)
def test_iqif_result_rejects_malformed_native_receipts(
    trace: object, spikes: object, final_v: object, match: str
) -> None:
    """IQIF requires integral bounded state, count, and final receipts."""
    with pytest.raises(FloatingPointError, match=match):
        iqif.normalise_result(
            cast(npt.ArrayLike, trace), spikes, final_v, n_steps=1, v_min=-10, v_max=10
        )


def test_mcculloch_pitts_rejects_non_numeric_output() -> None:
    """Binary event results cannot contain non-numeric trace or count objects."""
    with pytest.raises(FloatingPointError, match="non-numeric"):
        mcculloch_pitts.normalise_result(([object()], object()), expected_length=1)


@pytest.mark.parametrize("module", (go_alpha, mojo_alpha))
def test_alpha_native_facades_reject_mismatched_inhibitory_drive(module: ModuleType) -> None:
    """Alpha facades require scalar or exact-length inhibitory current."""
    with pytest.raises(ValueError, match="scalar or match"):
        module.simulate_alpha(*([0.0] * 11), [], [1.0])


def test_gpu_runtime_failure_is_latched_and_warned(monkeypatch: pytest.MonkeyPatch) -> None:
    """One CUDA runtime failure permanently selects the safe CPU path."""
    monkeypatch.setattr(gpu_backend, "_GPU_RUNTIME_BROKEN", False)
    with pytest.warns(UserWarning, match="falling back to NumPy"):
        gpu_backend._mark_gpu_runtime_broken(RuntimeError("CUDA unavailable"))
    assert gpu_backend._GPU_RUNTIME_BROKEN is True
