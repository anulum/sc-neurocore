# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of spike statistics that have no answer to their input

"""Test that spike statistics name an input they have no answer to, and answer the ones they can."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats

TIMES, TRAIN = np.array([0.1, 0.4]), np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0])
RAMP = np.arange(12.0)


@pytest.mark.parametrize("level", [0.0, 0.1, 0.7])
@pytest.mark.parametrize(
    "measure", [spike_stats.phase_locking_value, spike_stats.spike_phase_histogram]
)
def test_a_constant_signal_has_no_phase(measure: Callable[..., Any], level: float) -> None:
    """The mean of equal samples differs from them by rounding, which is no oscillation."""
    with pytest.raises(ValueError, match="lfp_signal is constant and has no phase"):
        measure(TRAIN, np.full(12, level))


@pytest.mark.parametrize("dt", [0.0, -0.001, np.inf, np.nan])
def test_a_coherence_needs_a_time_step(dt: float) -> None:
    """Without the length of a step there are no frequencies."""
    for coherence in (spike_stats.spike_field_coherence, spike_stats.spike_train_coherence):
        with pytest.raises(ValueError, match="dt must be finite and positive"):
            coherence(TRAIN, RAMP, dt)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_a_histogram_needs_a_bin(n_bins: int) -> None:
    """No bins hold no spikes and give no distance."""
    calls: list[Callable[[], Any]] = [
        lambda: spike_stats.spike_phase_histogram(TRAIN, RAMP, n_bins),
        lambda: spike_stats.earth_movers_distance(TIMES, TIMES, n_bins=n_bins),
        lambda: spike_stats.spike_sync_profile(TIMES, TIMES, n_bins),
        lambda: spike_stats.spike_profile(TIMES, TIMES, n_bins),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="n_bins must be at least 1"):
            call()


@pytest.mark.parametrize(("start", "end"), [(0.0, np.inf), (-np.inf, 1.0)])
def test_a_mean_over_time_needs_both_ends(start: float, end: float) -> None:
    """A recording without an end has pairs of spikes, but no mean over its time and no bins."""
    for measure in (
        spike_stats.spike_distance,
        spike_stats.adaptive_spike_distance,
        spike_stats.earth_movers_distance,
    ):
        with pytest.raises(ValueError, match="t_start and t_end must be finite"):
            measure(TIMES, TIMES, start, end)
    assert spike_stats.spike_sync(TIMES, TIMES + 0.01, start, end) == 1.0


def test_the_mass_of_one_train_cannot_move_to_a_silent_one() -> None:
    """The distance was the mean time from the spikes to the end of the recording."""
    silent = np.array([])
    assert np.isnan(spike_stats.earth_movers_distance(TIMES, silent))
    assert np.isnan(spike_stats.earth_movers_distance(silent, TIMES))
    assert spike_stats.earth_movers_distance(silent, silent) == 0.0
    assert spike_stats.earth_movers_distance(TIMES, TIMES + 0.2) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="t_end must not be earlier than t_start"):
        spike_stats.earth_movers_distance(TIMES, TIMES, 1.0, 0.0)


def test_a_train_does_not_cause_itself_however_large_its_values() -> None:
    """The history of the train is in both regressions, so its copy adds nothing."""
    train = (np.random.default_rng(1).random(4000) < 0.05).astype(np.float64)
    for size in (1.0, 1e6):
        causality = spike_stats.pairwise_granger_causality(size * train, size * train)
        assert causality == pytest.approx(0.0, abs=1e-9)


def test_a_single_neuron_is_a_chain_of_one() -> None:
    """Chains of one neuron are found when they are asked for, and none without neurons."""
    find = spike_stats.synfire_chain_detection
    assert find([TRAIN], min_chain_length=1) == find([TRAIN], min_chain_length=0) == [[0]]
    assert find([], min_chain_length=0) == []


@pytest.mark.parametrize(
    ("rate", "shape"), [(10.0, 0.0), (10.0, -1.0), (np.inf, 2.0), (np.nan, 2.0), (10.0, np.nan)]
)
def test_a_gamma_process_needs_a_rate_and_a_shape(rate: float, shape: float) -> None:
    """An infinite rate had made the drawing of intervals endless."""
    with pytest.raises(ValueError, match="rate_hz and shape must be finite and shape above zero"):
        spike_stats.gamma_process(rate, shape, 1.0)


def test_surrogates_name_a_number_out_of_range() -> None:
    """A negative bin had given back the train itself as its surrogate."""
    with pytest.raises(ValueError, match="bin_size must be at least 1, got -3"):
        spike_stats.surrogate_bin_shuffling(TRAIN, -3)
    with pytest.raises(ValueError, match="max_shift must be at least 0, got -1"):
        spike_stats.surrogate_spike_train_shifting(TRAIN, -1)
    with pytest.raises(ValueError, match="burst_mean must be a finite number from zero, got -1.0"):
        spike_stats.compound_poisson_process(5.0, -1.0, 1.0)


def test_a_train_without_a_step_is_empty() -> None:
    """A changing rate over no time gives no steps, like a constant one."""
    assert spike_stats.inhomogeneous_poisson(lambda time: 5.0, 0.0).size == 0


def test_a_rate_of_zero_gives_a_silent_train() -> None:
    """A changing rate that never rises above zero draws no spike in any of the steps."""
    train = spike_stats.inhomogeneous_poisson(lambda time: 0.0, 1.0)

    assert (train.size, train.sum()) == (1000, 0)
