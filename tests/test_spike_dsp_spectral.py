# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the spectra of spike trains

"""The spectra of spike trains against Parseval's theorem and trains with a known spectrum."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.spike_dsp import spike_fft, spike_power_spectrum


def _random(steps: int, chance: float, seed: int = 1) -> np.ndarray[Any, Any]:
    """Return a train of independent steps."""
    return (np.random.default_rng(seed).random(steps) < chance).astype(np.int8)


@pytest.mark.parametrize("steps", [1, 2, 499, 500])
@pytest.mark.parametrize("dt", [0.001, 0.25])
def test_the_density_adds_up_to_the_mean_of_the_squared_rate(steps: int, dt: float) -> None:
    """Parseval's theorem for an even and an odd number of steps; no window but one step."""
    train = _random(steps, 0.4)
    train[0] = 1
    frequencies, density = spike_power_spectrum(train, dt=dt, window_size=1)
    assert frequencies[-1] <= 0.5 / dt
    assert density.sum() / (steps * dt) == pytest.approx(np.mean((train / dt) ** 2))


def test_the_height_does_not_depend_on_the_length() -> None:
    """Independent steps with a chance of 5 % at 1 ms fire at 50 Hz: 2 x 50 x 0.95 at every one."""
    for steps in (4_000, 64_000):
        trains = np.stack([_random(steps, 0.05, seed) for seed in range(8)], axis=1)
        _, density = spike_power_spectrum(trains, dt=0.001, window_size=1)
        assert density.shape == (steps // 2 + 1, 8)
        assert density[1:-1].mean() == pytest.approx(95.0, rel=0.03)


def test_a_regular_train_has_power_at_its_rate_and_multiples_only() -> None:
    """A spike in every tenth step of 1 ms: 0, 100, 200, 300, 400 and 500 Hz."""
    train = np.zeros(1000, dtype=np.int8)
    train[::10] = 1
    frequencies, density = spike_power_spectrum(train, dt=0.001, window_size=1)
    assert frequencies[density > 1e-9].tolist() == pytest.approx([0, 100, 200, 300, 400, 500])


def test_the_window_takes_a_rhythm_of_its_own_length_away() -> None:
    """A mean over ten steps of a train with a period of ten steps is constant."""
    train = np.zeros(1000, dtype=np.int8)
    train[::10] = 1
    frequencies, density = spike_power_spectrum(train, dt=0.001, window_size=10)
    at_rhythm = np.argmin(np.abs(frequencies - 100.0))
    alone = spike_power_spectrum(train, dt=0.001, window_size=1)[1]
    assert density[at_rhythm] < 1e-3 * alone[at_rhythm]


def test_the_transform_starts_with_the_sum_of_the_rate() -> None:
    """20 spikes in steps of 1 ms are a sum of 20,000 Hz."""
    train = np.zeros(200, dtype=np.int8)
    train[::10] = 1
    frequencies, sizes = spike_fft(train, dt=0.001, window_size=1)
    assert frequencies[0] == 0.0
    assert frequencies[1] == pytest.approx(5.0)
    assert sizes[0] == pytest.approx(20_000.0)


@pytest.mark.parametrize("shape", [(64,), (64, 1), (64, 3)])
def test_every_channel_has_its_own_spectrum(shape: tuple[int, ...]) -> None:
    """The shape follows the train, and a channel gives what it gives alone."""
    trains = _random(int(np.prod(shape)), 0.3).reshape(shape)
    for transform in (spike_fft, spike_power_spectrum):
        _, values = transform(trains, window_size=4)
        assert values.shape == (33, *shape[1:])
        columns = values.reshape(33, -1)
        for channel in range(columns.shape[1]):
            _, alone = transform(trains.reshape(64, -1)[:, channel], window_size=4)
            assert np.allclose(columns[:, channel], alone)


def test_a_step_and_a_window_that_mean_nothing_are_refused() -> None:
    """Neither a length of 0 nor one without end; at least one step in the window."""
    for dt in (0.0, -0.001, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="dt must be positive"):
            spike_fft(np.ones(10), dt=dt)
    with pytest.raises(ValueError, match="window_size must be at least 1"):
        spike_power_spectrum(np.ones(10), window_size=0)
