# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the filters of spike trains

"""The spike filters against SciPy's linear filters and against sums worked out by hand."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.signal import lfilter

from sc_neurocore.spike_dsp import SpikeFIR, SpikeIIR, spike_convolve


def _trains(steps: int, channels: int) -> np.ndarray[Any, Any]:
    """Return random trains with a spike in three of ten steps."""
    return (np.random.default_rng(3).random((steps, channels)) < 0.3).astype(np.int8)


@pytest.mark.parametrize("weights", [[1.0], [0.5, 0.25, -0.5, 1.0], [0.125] * 20])
@pytest.mark.parametrize("steps", [1, 7, 400])
def test_the_fir_filter_fires_where_the_linear_filter_reaches_the_threshold(
    weights: list[float], steps: int
) -> None:
    """The weights are powers of two, so both sums are exact; every step counts, also the first."""
    trains = _trains(steps, 3)
    linear = lfilter(weights, [1.0], trains.astype(float), axis=0)
    fired = SpikeFIR(np.array(weights), threshold=0.5).filter(trains)
    assert np.array_equal(fired, linear >= 0.5)
    assert fired.dtype == np.int8


def test_a_spike_in_the_first_step_is_heard_at_once() -> None:
    """One spike gives the weights back, from the step of the spike on."""
    spikes = np.zeros(6, dtype=np.int8)
    spikes[0] = 1
    fired = SpikeFIR(np.array([1.0, 0.0, 1.0]), threshold=1.0).filter(spikes)
    assert fired.tolist() == [1, 0, 1, 0, 0, 0]


def test_a_convolution_is_the_fir_filter() -> None:
    """Both names give the same, for one train and for several."""
    kernel = np.array([0.5, 0.3, 0.2])
    trains = _trains(50, 2)
    fired = spike_convolve(trains, kernel, threshold=0.3)
    assert np.array_equal(fired, SpikeFIR(kernel, 0.3).filter(trains))
    assert np.array_equal(spike_convolve(trains[:, 1], kernel, threshold=0.3), fired[:, 1])


def test_the_leaky_filter_fires_after_the_steps_that_the_sum_needs() -> None:
    """With half of the state left, 0.5, 0.75 and 0.875 follow; 0.8 is reached every third step."""
    fired = SpikeIIR(decay=0.5, threshold=0.8, gain=0.5).filter(np.ones(9, dtype=np.int8))
    assert fired.tolist() == [0, 0, 1] * 3


def test_the_leaky_filter_forgets() -> None:
    """Two spikes fire together when they are close and not when the state has leaked away."""
    spikes = np.zeros(20, dtype=np.int8)
    spikes[[2, 3, 10, 14]] = 1
    fired = SpikeIIR(decay=0.8, threshold=0.8, gain=0.5).filter(spikes)
    assert np.flatnonzero(fired).tolist() == [3]


@pytest.mark.parametrize("kind", [SpikeFIR(np.array([0.5, 0.5])), SpikeIIR()])
@pytest.mark.parametrize("shape", [(20,), (20, 1), (20, 4)])
def test_the_output_has_the_shape_of_the_input(
    kind: SpikeFIR | SpikeIIR, shape: tuple[int, ...]
) -> None:
    """One channel stays a column."""
    assert kind.filter(np.ones(shape, dtype=np.int8)).shape == shape


@pytest.mark.parametrize("weights", [[], [[1.0]], [float("nan")], [float("inf")]])
def test_weights_that_make_no_filter_are_refused(weights: Any) -> None:
    """No weight, a table and values that are no numbers."""
    with pytest.raises(ValueError, match="coefficients must be"):
        SpikeFIR(np.array(weights)).filter(np.ones(5))


def test_a_threshold_that_is_no_number_is_refused() -> None:
    """Nothing reaches it, so the output would be silent without a word."""
    with pytest.raises(ValueError, match="threshold must be a number"):
        SpikeFIR(np.array([1.0]), threshold=float("nan")).filter(np.ones(5))


@pytest.mark.parametrize("decay", [-0.1, 1.1, float("nan")])
def test_a_decay_outside_0_to_1_is_refused(decay: float) -> None:
    """The state would grow by itself or change its sign."""
    with pytest.raises(ValueError, match="decay must lie from 0 to 1"):
        SpikeIIR(decay=decay).filter(np.ones(5))


@pytest.mark.parametrize(
    ("threshold", "gain"), [(0.0, 0.5), (float("nan"), 0.5), (1.0, float("inf"))]
)
def test_a_threshold_that_silence_reaches_is_refused(threshold: float, gain: float) -> None:
    """With a threshold of 0 every step would fire."""
    with pytest.raises(ValueError, match="threshold must be above 0"):
        SpikeIIR(threshold=threshold, gain=gain).filter(np.ones(5))


@pytest.mark.parametrize("spikes", [np.ones((2, 2, 2)), np.ones(0), np.array(1.0)])
def test_what_is_no_train_is_refused(spikes: np.ndarray[Any, Any]) -> None:
    """A cube, an empty array and a single number."""
    with pytest.raises(ValueError, match="spikes must have the shape"):
        SpikeIIR().filter(spikes)


def test_a_train_with_a_value_that_is_no_number_is_refused() -> None:
    """It would silence the leaky filter from that step on."""
    with pytest.raises(ValueError, match="spikes must be finite"):
        SpikeIIR().filter(np.array([1.0, float("nan"), 1.0]))
