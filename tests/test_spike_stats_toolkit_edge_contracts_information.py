# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (information) from former test_spike_stats_toolkit_edge_contracts.py

"""Information measures at the edges: too little data, refused input and exact simple cases."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.information import (
    kozachenko_leonenko_mi,
    mutual_information,
    noise_entropy,
    spike_train_entropy,
    stimulus_specific_information,
    time_rescaling_ks_test,
    transfer_entropy,
)


def test_mutual_information_of_a_copy_and_of_its_opposite() -> None:
    """A train of 32 spikes in 64 steps shares 1 bit per step with its copy and its opposite."""
    train = np.tile([1, 0, 0, 1], 16)
    assert mutual_information(train, train.copy(), bin_size=1) == pytest.approx(1.0)
    assert mutual_information(train, 1 - train, bin_size=1) == pytest.approx(1.0)


def test_transfer_entropy_of_a_train_that_predicts_itself() -> None:
    """An alternating target leaves nothing for its source to add."""
    target = np.tile([1, 0], 32)
    assert transfer_entropy(np.roll(target, 1), target, bin_size=1) == 0.0


def test_transfer_entropy_needs_more_bins_than_the_lag() -> None:
    """Trains shorter than the lag transfer nothing."""
    assert transfer_entropy(np.zeros(3), np.zeros(3), lag=5) == 0.0


@pytest.mark.parametrize("lag", [0, -2])
def test_transfer_entropy_needs_a_past(lag: int) -> None:
    """Without a lag the past would be the present."""
    with pytest.raises(ValueError, match=f"lag must be at least 1, got {lag}"):
        transfer_entropy(np.ones(100), np.ones(100), lag=lag)


def test_a_train_shorter_than_one_word_has_no_entropy() -> None:
    """Both word entropies are NaN when not even one word fits."""
    assert np.isnan(spike_train_entropy(np.zeros(2), word_length=5))
    assert np.isnan(noise_entropy(np.zeros(79), n_trials=2, bin_size=10, word_length=4))
    assert noise_entropy(np.zeros(80), n_trials=2, bin_size=10, word_length=4) == 0.0


@pytest.mark.parametrize("word_length", [0, 65])
def test_a_word_has_1_to_64_bins(word_length: int) -> None:
    """Other word lengths are refused with and without the Rust helper."""
    with pytest.raises(ValueError, match="word_length must be between 1 and 64"):
        spike_train_entropy(np.ones(100), bin_size=1, word_length=word_length)


@pytest.mark.parametrize(("n_trials", "word_length"), [(1, 4), (2, 0)])
def test_noise_needs_two_repeats_and_a_word(n_trials: int, word_length: int) -> None:
    """One repeat cannot show how repeats differ."""
    with pytest.raises(ValueError, match="n_trials must be at least 2"):
        noise_entropy(np.ones(100), n_trials=n_trials, bin_size=1, word_length=word_length)


def test_stimulus_information_of_silence_and_of_no_trials() -> None:
    """Counts that are all zero tell nothing; no trials give no values."""
    np.testing.assert_array_equal(
        stimulus_specific_information(np.zeros(4), np.array([0, 0, 1, 1])), [0.0, 0.0]
    )
    assert stimulus_specific_information(np.array([]), np.array([])).size == 0


@pytest.mark.parametrize("stimuli", [np.zeros(3), np.zeros((4, 1))])
def test_each_trial_has_one_count_and_one_stimulus(stimuli: np.ndarray[tuple[int, ...]]) -> None:
    """Arrays that do not pair up are refused."""
    with pytest.raises(ValueError, match="one entry per trial"):
        stimulus_specific_information(np.zeros(4), stimuli)


def test_the_neighbour_estimate_needs_more_than_k_samples() -> None:
    """With as many samples as neighbours, counted in the shorter array, the estimate is NaN."""
    assert np.isnan(kozachenko_leonenko_mi(np.arange(3.0), np.arange(9.0), k=3))
    assert kozachenko_leonenko_mi(np.arange(4.0), np.arange(9.0), k=3) >= 0.0


def test_the_neighbour_estimate_refuses_input_without_distances() -> None:
    """There is no neighbour number 0, and no distance to a value that is not finite."""
    x = np.arange(8.0)
    with pytest.raises(ValueError, match="k must be at least 1"):
        kozachenko_leonenko_mi(x, x, k=0)
    for bad in (np.nan, np.inf):
        broken = np.append(x[:-1], bad)
        for pair in ((x, broken), (broken, x)):
            with pytest.raises(ValueError, match="must be finite"):
                kozachenko_leonenko_mi(*pair)


def test_the_ks_test_needs_five_spikes_inside_the_recording() -> None:
    """Spikes outside do not count, and with four inside there is no statistic."""
    times = np.array([-0.5, 0.1, 0.3, 0.6, 0.8, 1.2])
    statistic, passes = time_rescaling_ks_test(times, lambda t: 5.0)
    assert np.isnan(statistic)
    assert passes is False
    inside, _ = time_rescaling_ks_test(np.append(times, 0.9), lambda t: 5.0)
    assert inside == time_rescaling_ks_test(np.array([0.1, 0.3, 0.6, 0.8, 0.9]), lambda t: 5.0)[0]
