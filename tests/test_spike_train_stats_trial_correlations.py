# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the noise and signal correlation

"""The noise and the signal correlation against examples worked out by hand."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import noise_correlation, signal_correlation

#: Counts in bins of two steps: neuron A [2, 0] and [0, 2], neuron B [1, 0] and [1, 1].
NEURON_A = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
NEURON_B = np.array([[1, 0, 0, 0], [0, 1, 1, 0]], dtype=np.uint8)


def _trials(
    rng: np.random.Generator, rate: np.ndarray[Any, Any], trials: int
) -> np.ndarray[Any, Any]:
    """Draw spike trains with the given probability per step."""
    trains: np.ndarray[Any, Any] = (rng.random((trials, rate.size)) < rate).astype(np.uint8)
    return trains


def test_noise_correlation_by_hand() -> None:
    """Residuals [1, -1, -1, 1] and [0, -1/2, 0, 1/2] have the correlation 1 / sqrt(2)."""
    result = noise_correlation([NEURON_A, NEURON_B], bin_size=2)
    assert result == pytest.approx(np.array([[1.0, np.sqrt(0.5)], [np.sqrt(0.5), 1.0]]))


def test_signal_correlation_by_hand() -> None:
    """Mean responses [2, 1, 0] and [1, 1/2, 3/2] have the correlation -1/2."""
    first = np.array([[1, 1, 0, 1, 0, 0], [1, 1, 1, 0, 0, 0]])
    second = np.array([[1, 0, 0, 0, 1, 1], [0, 1, 1, 0, 0, 1]])
    result = signal_correlation([first, second], bin_size=2)
    assert result == pytest.approx(np.array([[1.0, -0.5], [-0.5, 1.0]]))


def test_a_shared_stimulus_is_signal_and_not_noise() -> None:
    """Two neurons with one rate profile and independent spikes share the signal only."""
    rng = np.random.default_rng(23)
    rate = np.repeat(np.tile([0.05, 0.4], 10), 50)
    trains = [_trials(rng, rate, 200), _trials(rng, rate, 200)]
    assert signal_correlation(trains)[0, 1] > 0.99
    assert noise_correlation(trains)[0, 1] == pytest.approx(0.0, abs=0.05)


def test_a_shared_fluctuation_is_noise() -> None:
    """Two neurons whose rate changes together from trial to trial share noise."""
    rng = np.random.default_rng(29)
    level = np.where(rng.random((200, 1)) < 0.5, 0.05, 0.4) * np.ones(1000)
    trains = [(rng.random(level.shape) < level).astype(np.uint8) for _ in range(2)]
    assert noise_correlation(trains)[0, 1] > 0.9


def test_a_neuron_without_variability_correlates_with_nothing() -> None:
    """Counts that never vary give 0 beside the diagonal and not an undefined value."""
    same = np.tile(NEURON_A[:1], (2, 1))
    assert noise_correlation([same, NEURON_B], bin_size=2).tolist() == [[1.0, 0.0], [0.0, 1.0]]
    silent = np.zeros((2, 4), dtype=np.uint8)
    assert signal_correlation([silent, NEURON_B], bin_size=2).tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_one_trial_has_no_noise_estimate() -> None:
    """A single train per neuron holds signal and noise together."""
    with pytest.raises(ValueError, match="at least two trials"):
        noise_correlation([NEURON_A[0], NEURON_B[0]])


@pytest.mark.parametrize("second", [NEURON_B[:1], np.zeros((2, 2, 4))])
def test_neurons_need_the_same_trials(second: np.ndarray[Any, Any]) -> None:
    """Different numbers of trials cannot be compared trial by trial."""
    with pytest.raises(ValueError, match="same trials"):
        noise_correlation([NEURON_A, second])
