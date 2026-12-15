# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Excitatory/inhibitory network engine-binding contracts

"""Installed-extension contracts for the seeded E/I network binding."""

from __future__ import annotations

import importlib
import sys
from typing import Any, cast

import numpy as np
import pytest

from tests.engine_requirement import require_engine

require_engine()
import sc_neurocore_engine as engine
from sc_neurocore_engine.studio import get_ei_network_simulator

extension = importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")


def _simulate() -> dict[str, Any]:
    # The default external drive (12 Hz per input, 1.3x threshold). These
    # pins used to need 5,000 Hz, because the old model never fired below
    # about 1,000 Hz; see tests/test_studio_ei_network_model.py.
    return cast(
        dict[str, Any],
        extension.py_simulate_ei_network(
            n_exc=20,
            n_inh=5,
            duration=100.0,
            dt=0.1,
            ext_rate=12.0,
            seed=7,
        ),
    )


def test_exported_name_signature_and_bridge_identity_are_stable() -> None:
    """The engine exports the simulator under one name with a stable signature."""
    function = extension.py_simulate_ei_network

    assert function.__name__ == "py_simulate_ei_network"
    assert function.__module__ == "sc_neurocore_engine.sc_neurocore_engine"
    assert function.__text_signature__ == (
        "(n_exc=80, n_inh=20, w_ee=0.1, w_ei=0.4, w_ie=0.1, "
        "w_ii=0.4, p_conn=0.2, ext_rate=12.0, duration=200.0, dt=0.1, seed=42)"
    )
    assert engine.py_simulate_ei_network is function
    assert get_ei_network_simulator() is function


def test_seeded_spiking_trace_is_deterministic_and_typed() -> None:
    """The same seed yields the same typed spike arrays."""
    first = _simulate()
    second = _simulate()

    assert first["n_exc"] == 20
    assert first["n_inh"] == 5
    assert first["n_total"] == 25
    assert first["n_spikes"] == 70
    # Rates count silent time: 57 and 13 spikes over 20 and 5 neurons in 0.1 s.
    assert first["mean_exc_rate"] == 28.5
    assert first["mean_inh_rate"] == 26.0
    for key in ("spike_times", "spike_neurons", "rate_time", "exc_rates", "inh_rates"):
        np.testing.assert_array_equal(first[key], second[key])
        assert first[key].flags.c_contiguous
    assert first["spike_times"].dtype == np.float64
    assert first["spike_neurons"].dtype == np.int64
    np.testing.assert_array_equal(first["spike_neurons"][:10], [4, 12, 18, 11, 13, 8, 9, 20, 17, 5])


def test_short_quiescent_network_preserves_rate_grid_and_empty_arrays() -> None:
    """A run without spikes keeps its rate grid and returns empty spike arrays."""
    result = extension.py_simulate_ei_network(n_exc=2, n_inh=1, duration=1.0, dt=0.1, seed=42)

    assert result["n_total"] == 3
    assert result["n_spikes"] == 0
    assert result["spike_times"].shape == (0,)
    assert result["spike_neurons"].shape == (0,)
    np.testing.assert_array_equal(result["rate_time"], np.arange(10) * 0.1)
    np.testing.assert_array_equal(result["exc_rates"], np.zeros(10))
    np.testing.assert_array_equal(result["inh_rates"], np.zeros(10))


def test_seeded_native_decimal_grid_preserves_the_last_step() -> None:
    """Check native rate bins and the complete seeded trace at a decimal boundary."""
    simulate = get_ei_network_simulator()
    kwargs = {"n_exc": 10, "n_inh": 5, "dt": 0.1, "ext_rate": 600.0, "seed": 42}
    before = simulate(**kwargs, duration=0.29999999999999993)
    exact = simulate(**kwargs, duration=0.3)
    after = simulate(**kwargs, duration=0.30000000000000004)
    np.testing.assert_array_equal(before["rate_time"], [0.0, 0.1])
    np.testing.assert_array_equal(exact["rate_time"], [0.0, 0.1, 0.2])
    assert exact["n_spikes"] > before["n_spikes"]
    for key in ("rate_time", "spike_times", "spike_neurons", "exc_rates", "inh_rates"):
        np.testing.assert_array_equal(exact[key], after[key])


def test_native_decimal_grid_retains_the_execution_cap() -> None:
    """Observe exactly 50,000 simulated steps when the requested grid is much longer."""
    tick = 1e-32
    result = get_ei_network_simulator()(duration=1.0, dt=tick, n_exc=2, n_inh=1, ext_rate=0.0)
    np.testing.assert_array_equal(result["rate_time"], np.arange(100) * 500 * tick)
    assert result["n_spikes"] == 0


def test_native_decimal_grid_accepts_a_duration_shorter_than_one_step() -> None:
    """The native grid stays empty when a positive request has no complete step."""
    result = get_ei_network_simulator()(duration=0.001, dt=1e30, n_exc=2, n_inh=1, ext_rate=0.0)
    assert result["rate_time"].size == 0
    assert result["spike_times"].size == 0


@pytest.mark.parametrize(("duration", "dt"), ((float("nan"), 0.1), (1.0, 0.0), (1.0, float("inf"))))
def test_native_binding_refuses_an_invalid_clock(duration: float, dt: float) -> None:
    """Match Python's finite-clock admission contract through the native API."""
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        get_ei_network_simulator()(n_exc=2, n_inh=1, duration=duration, dt=dt)


@pytest.mark.parametrize(
    ("n_exc", "error", "message"),
    (
        (-1, OverflowError, "can't convert negative int to unsigned"),
        (1.5, TypeError, "'float' object cannot be interpreted as an integer"),
    ),
)
def test_population_size_conversion_errors_are_stable(
    n_exc: object, error: type[BaseException], message: str
) -> None:
    """An unusable population size is refused with a stable error and message."""
    with pytest.raises(error) as captured:
        extension.py_simulate_ei_network(n_exc=n_exc)
    assert str(captured.value) == message
    if sys.version_info >= (3, 11):
        assert captured.value.__notes__ == ["while processing 'n_exc'"]
