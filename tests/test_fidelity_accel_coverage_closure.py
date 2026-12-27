# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fidelity accelerator boundary coverage

"""Refusals of the Mojo wrapper of the working-memory network."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

import numpy as np
import pytest


def _mojo_network_shell() -> tuple[ModuleType, Any]:
    """Build a real-spec Mojo facade shell without invoking the native constructor."""
    module = importlib.import_module("sc_neurocore.accel.mojo.sc_compte_wm_network")
    network = object.__new__(module.SCCompteWMMojoNetwork)
    network.spec = module.SCCompteWMNetworkSpec()
    network._state = network._initial_state()
    return module, network


def test_mojo_network_import_unavailable_provenance_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The network facade records library absence and preserves source/runtime custody."""
    module = importlib.import_module("sc_neurocore.accel.mojo.sc_compte_wm_network")
    original_cdll = module.ctypes.CDLL
    monkeypatch.setattr(module.ctypes, "CDLL", lambda _path: (_ for _ in ()).throw(OSError()))
    reloaded = importlib.reload(module)
    assert reloaded._LIBRARY is None
    with pytest.raises(RuntimeError, match="unavailable"):
        reloaded.SCCompteWMMojoNetwork()
    monkeypatch.setattr(module.ctypes, "CDLL", original_cdll)
    module = importlib.reload(module)
    _, network = _mojo_network_shell()
    provenance = network.provenance
    assert len(provenance.source_sha256) == len(provenance.library_sha256) == 64
    network._state.step_index = 7
    network.reset()
    assert network._state.step_index == 0


def test_mojo_network_spectrum_counter_and_input_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native preprocessing and counter failures cannot expose partial arrays."""
    module, network = _mojo_network_shell()
    module._SPECTRUM_CACHE.clear()
    failed_spectrum = type(
        "Library",
        (),
        {"sc_compte_wm_network_kernel_spectrum_c": staticmethod(lambda *_args: 1)},
    )()
    monkeypatch.setattr(module, "_LIBRARY", failed_spectrum)
    with pytest.raises(RuntimeError, match="footprint"):
        network._spectrum(1.0, 10.0)

    failed_counter = type(
        "Library",
        (),
        {"sc_compte_wm_network_counter_poisson_c": staticmethod(lambda *_args: 1)},
    )()
    monkeypatch.setattr(module, "_LIBRARY", failed_counter)
    with pytest.raises(RuntimeError, match="counter-Poisson"):
        network._counter_events(1, 0, 0)
    with pytest.raises(ValueError, match="shape"):
        network._events("events", [], 1)
    with pytest.raises(ValueError, match="non-negative"):
        network._events("events", [-1], 1)
    with pytest.raises(ValueError, match="shape"):
        network._current([0.0])


def test_mojo_network_state_validation_covers_each_safety_envelope() -> None:
    """Checkpoint validation rejects scalar, geometry, voltage, and channel defects."""
    _module, network = _mojo_network_shell()
    state = network._initial_state()
    state.step_index = True
    with pytest.raises(ValueError, match="step_index"):
        network._validate_state(state)
    state = network._initial_state()
    state.v_exc_mv = state.v_exc_mv[:-1]
    with pytest.raises(ValueError, match="shape"):
        network._validate_state(state)
    state = network._initial_state()
    state.v_exc_mv[0] = 101.0
    with pytest.raises(ValueError, match="excitatory voltage"):
        network._validate_state(state)
    state = network._initial_state()
    state.v_inh_mv[0] = 101.0
    with pytest.raises(ValueError, match="inhibitory voltage"):
        network._validate_state(state)
    state = network._initial_state()
    state.external_ampa_exc[0] = -1.0
    with pytest.raises(ValueError, match="channel state"):
        network._validate_state(state)
    state = network._initial_state()
    state.recurrent_nmda[0] = 2.0
    with pytest.raises(ValueError, match="bounded by one"):
        network._validate_state(state)


def test_mojo_network_step_stimulus_and_run_validation() -> None:
    """Step pairing, localized current, timing, windows, and epochs fail closed."""
    module, network = _mojo_network_shell()
    with pytest.raises(ValueError, match="supplied together"):
        network.step(external_exc_events=np.zeros(2048, dtype=np.int64))
    stimulus = module.SCCompteWMStimulus(0.0, 0.02, 1.0, center_deg=0.0)
    current = network._stimulus_current(0.0, (stimulus,))
    assert current.shape == (2048,)
    assert np.max(current) > 0.0
    with pytest.raises(ValueError, match="duration_ms"):
        network.run(np.nan)
    with pytest.raises(ValueError, match="integral number"):
        network.run(0.03)
    with pytest.raises(ValueError, match="statistics_window_ms"):
        network.run(0.02, statistics_window_ms=np.nan)
    with pytest.raises(ValueError, match="integral number"):
        network.run(0.02, statistics_window_ms=0.03)
    late = module.SCCompteWMStimulus(0.02, 0.02, 1.0, center_deg=0.0)
    with pytest.raises(ValueError, match="within"):
        network.run(0.02, stimuli=(late,), statistics_window_ms=0.02)
