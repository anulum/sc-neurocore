# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bursts of a compound Poisson process

"""Number and length of the bursts of a compound Poisson process in a train of single spikes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import compound_poisson_process


def run_lengths(train: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the lengths of the runs of neighbouring spikes in steps."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0.0], train, [0.0]])))
    return edges[1::2] - edges[::2]


def test_the_mean_rate_is_that_of_events_times_burst() -> None:
    """2 events per second with 3 spikes each are 6 spikes per second."""
    train = compound_poisson_process(2.0, 3.0, 500.0, seed=4)
    # A sum of Poisson(1000) many Poisson(3) numbers has the variance 1000 * (3 + 9). Four of its
    # standard deviations, and 1 % for the spikes that bursts in one place share.
    assert train.sum() == pytest.approx(3000, abs=4 * np.sqrt(12000) + 30)


@pytest.mark.parametrize("dt", [1e-3, 1e-4])
def test_a_burst_takes_one_step_for_each_spike(dt: float) -> None:
    """The runs have the mean of a Poisson number that is not zero, whatever a step lasts."""
    runs = run_lengths(compound_poisson_process(2.0, 3.0, 400.0, dt=dt, seed=5))
    mean = 3 / (1 - np.exp(-3))
    variance = mean * (1 + 3 - mean)
    # Four standard errors, and 1 % for bursts that touch.
    assert runs.mean() == pytest.approx(mean, abs=4 * np.sqrt(variance / runs.size) + 0.03)


def test_an_event_can_bring_no_spike() -> None:
    """With a burst mean of 0.5 only 1 - exp(-0.5) of the events are seen."""
    events = run_lengths(compound_poisson_process(2.0, 0.5, 1000.0, seed=6)).size
    seen = 2000 * (1 - np.exp(-0.5))
    # Four standard deviations of a Poisson count.
    assert events == pytest.approx(seen, abs=4 * np.sqrt(seen))


def test_a_burst_ends_with_the_train() -> None:
    """A train of one step holds one spike of a long burst."""
    assert compound_poisson_process(1000.0, 50.0, 0.001).tolist() == [1.0]
