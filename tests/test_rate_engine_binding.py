# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's firing rates against the Python functions

"""Smoothed rates and histograms of the compiled engine against the Python functions."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()

KERNELS = ("gaussian", "exponential", "rectangular")


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("steps", [0, 1, 25, 700])
def test_rates_have_the_values_of_python(kernel: str, steps: int) -> None:
    """Trains shorter and longer than the kernel give the same rate at every step."""
    train = np.random.default_rng(steps).poisson(0.2, steps).astype(np.float64)
    for dt, sigma_ms in ((0.001, 10.0), (0.0001, 0.3), (0.002, 0.5)):
        got = engine.py_instantaneous_rate(train, dt, kernel, sigma_ms)
        python = spike_stats.instantaneous_rate(train, dt, kernel, sigma_ms)
        np.testing.assert_allclose(got, python, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(
        engine.py_instantaneous_rate(train), spike_stats.instantaneous_rate(train), atol=1e-9
    )


def test_an_exponential_rate_is_zero_before_the_spike() -> None:
    """One spike at step 50 has its largest rate at step 50 and none before."""
    train = np.zeros(120)
    train[50] = 1.0
    rate = engine.py_instantaneous_rate(train, 0.001, "exponential", 10.0)
    assert not rate[:50].any()
    assert int(np.argmax(rate)) == 50
    np.testing.assert_allclose(rate[50:100] / rate[50], np.exp(-np.arange(50) / 10), rtol=1e-12)


@pytest.mark.parametrize(
    ("bin_ms", "dt"), [(10.0, 0.001), (2.5, 0.001), (0.3, 0.0001), (0.2, 0.001)]
)
def test_histograms_have_the_values_of_python(bin_ms: float, dt: float) -> None:
    """Trials of other lengths give the same rates and centres, also for parts of a step."""
    rng = np.random.default_rng(3)
    trials = [rng.poisson(0.1, size).astype(np.float64) for size in (90, 0, 41, 77)]
    got = engine.py_psth(trials, bin_ms, dt)
    for one, other in zip(got, spike_stats.psth(trials, bin_ms, dt), strict=True):
        np.testing.assert_allclose(one, other, rtol=1e-12)


def test_no_trials_and_arrays_with_strides() -> None:
    """No trials give no bins, and a view of every second step gives the rate of its copy."""
    rates, centres = engine.py_psth([])
    assert rates.size == 0 and centres.size == 0
    wide = np.random.default_rng(9).poisson(0.3, 200).astype(np.float64)
    np.testing.assert_array_equal(
        engine.py_instantaneous_rate(wide[::2]), engine.py_instantaneous_rate(wide[::2].copy())
    )


def test_unusable_arguments_are_refused_as_in_python() -> None:
    """An unknown kernel, a negative width and a step of zero raise the same messages."""
    train = np.ones(10)
    for rate, histogram in (
        (spike_stats.instantaneous_rate, spike_stats.psth),
        (engine.py_instantaneous_rate, engine.py_psth),
    ):
        with pytest.raises(ValueError, match=r"^Unknown kernel: triangular$"):
            rate(train, kernel="triangular")
        with pytest.raises(ValueError, match=r"^cannot count steps of 1.0 in -2.0: "):
            rate(train, sigma_ms=-2.0)
        with pytest.raises(ValueError, match=r"^cannot count steps of 0.0 in 10.0: "):
            histogram([train], dt=0.0)
