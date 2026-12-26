# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the rhythm that PINGCircuit.dominant_frequency reads from the spikes

"""Compare the frequency from the spectrum with the time between the volleys themselves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.network.gamma_oscillation import PINGCircuit

CIRCUIT = PINGCircuit(n_excitatory=4, n_inhibitory=2, seed=1)


def _volleys(period_ms: int, duration_ms: int) -> list[np.ndarray[Any, Any]]:
    """Let four cells fire together once in every period, in steps of 1 ms."""
    return [np.full(4, step % period_ms == 3) for step in range(duration_ms)]


@pytest.mark.parametrize(
    ("seed", "drive", "tau_gaba"),
    [
        (0, 2.0, 9.0),
        (1, 2.0, 9.0),
        (2, 2.0, 9.0),
        (3, 2.0, 9.0),
        (42, 2.0, 9.0),
        (42, 2.0, 18.0),
        (0, 3.0, 9.0),
        (2, 6.0, 9.0),
    ],
)
def test_the_frequency_is_that_of_the_volleys(seed: int, drive: float, tau_gaba: float) -> None:
    """The circuit gives one volley in each period, whatever line of the spectrum is strongest."""
    circuit = PINGCircuit(seed=seed, i_drive_e_mean=drive, tau_gaba=tau_gaba)
    for _ in range(1000):
        circuit.step(dt=0.1)
    log = [circuit.step(dt=0.1)[0] for _ in range(5000)]
    times = 0.1 * np.flatnonzero([np.any(spikes) for spikes in log])
    starts = times[1:][np.diff(times) > 3.0]
    volleys_per_second = 1000.0 / np.mean(np.diff(starts))
    assert circuit.dominant_frequency(log, dt=0.1) == pytest.approx(volleys_per_second, rel=0.1)


@pytest.mark.parametrize("period_ms", [7, 11, 24, 41, 90])
def test_a_regular_volley_train_has_the_frequency_of_its_period(period_ms: int) -> None:
    """The error stays below half of the resolution 1 / T of a log of 700 ms."""
    log = _volleys(period_ms, 700)
    measured = CIRCUIT.dominant_frequency(log, dt=1.0)
    assert measured == pytest.approx(1000.0 / period_ms, abs=0.5 / 0.7)


@pytest.mark.parametrize("bin_ms", [0.25, 0.3, 0.6, 1.0])
def test_a_bin_width_between_the_steps_keeps_the_rate_and_the_frequency(bin_ms: float) -> None:
    """Cells that fire in every step of 0.1 ms fire at 10 kHz, those in every 10 ms at 100 Hz."""
    steady = [np.full(4, True) for _ in range(600)]
    rate = CIRCUIT.population_rate(steady, dt=0.1, bin_ms=bin_ms)
    assert rate == pytest.approx(np.full(rate.size, 10_000.0))
    assert rate.size == 600 // {0.25: 2, 0.3: 3, 0.6: 6, 1.0: 10}[bin_ms]
    volleys = [np.full(4, step % 100 == 3) for step in range(6000)]
    measured = CIRCUIT.dominant_frequency(volleys, dt=0.1, bin_ms=bin_ms)
    assert measured == pytest.approx(100.0, abs=0.5 / 0.6)


def test_the_band_limits_the_answer() -> None:
    """A rhythm in the band is found; of one below the band only a multiple is."""
    log = _volleys(40, 1000)
    assert CIRCUIT.dominant_frequency(log, dt=1.0) == pytest.approx(25.0, abs=0.5)
    assert CIRCUIT.dominant_frequency(log, dt=1.0, f_min=0.0) == pytest.approx(25.0, abs=0.5)
    multiple = CIRCUIT.dominant_frequency(log, dt=1.0, f_min=30.0)
    assert multiple >= 30.0
    assert multiple / 25.0 == pytest.approx(round(multiple / 25.0), abs=0.02)
    assert CIRCUIT.dominant_frequency(log, dt=1.0, f_min=600.0, f_max=700.0) == 0.0


@pytest.mark.parametrize(
    "log",
    [
        pytest.param([], id="no-steps"),
        pytest.param(_volleys(5, 15), id="fewer-than-16-bins"),
        pytest.param([np.zeros(4, dtype=bool)] * 100, id="silent"),
        pytest.param([np.ones(4, dtype=bool)] * 100, id="every-cell-in-every-step"),
    ],
)
def test_a_log_without_a_rhythm_gives_zero(log: list[np.ndarray[Any, Any]]) -> None:
    """Too little, nothing or always the same has no frequency."""
    assert CIRCUIT.dominant_frequency(log, dt=1.0) == 0.0
