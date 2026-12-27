# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPoissonInput from former test_network_monitors_stimulus.py

"""The Poisson input: its random numbers, its rate and variance, and what it refuses."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.network import Network, Population
from sc_neurocore.network.stimulus import PoissonInput
from sc_neurocore.neurons import StochasticLIFNeuron


class TestPoissonInput:
    """Construction parameters of PoissonInput."""

    def test_creation(self) -> None:
        """The channel count and rate given at construction are stored."""
        pi = PoissonInput(n=20, rate_hz=100.0, weight=1.0, dt=0.001, seed=42)
        assert pi.n == 20
        assert pi.rate_hz == 100.0
        assert pi.sources == 1

    def test_rate_stored(self) -> None:
        """The rate and weight given at construction are stored."""
        pi = PoissonInput(n=5, rate_hz=50.0, weight=2.0, dt=0.001, seed=42)
        assert pi.rate_hz == 50.0
        assert pi.weight == 2.0


def test_one_source_fires_where_a_uniform_number_lies_below_the_probability() -> None:
    """The input with one source draws one uniform number for each neuron and step."""
    drive = PoissonInput(n=50, rate_hz=300.0, weight=2.0, seed=7)
    numbers = np.random.default_rng(7)
    for step in range(20):
        expected = np.where(numbers.random(50) < 0.3, 2.0, 0.0)
        np.testing.assert_array_equal(drive.get_current(step), expected)


@pytest.mark.parametrize("sources", [1, 4, 1000])
def test_mean_and_variance_are_those_of_independent_sources(sources: int) -> None:
    """The spikes in a step have the mean and variance of the sum of the sources."""
    drive = PoissonInput(n=2000, rate_hz=800.0 / sources, weight=0.5, seed=3, sources=sources)
    spikes = np.concatenate([drive.get_current(step) for step in range(100)]) / 0.5
    probability = 0.8 / sources
    np.testing.assert_array_equal(spikes, np.round(spikes))
    assert spikes.min() >= 0 and spikes.max() <= sources
    assert spikes.mean() == pytest.approx(0.8, abs=0.01)
    assert spikes.var() == pytest.approx(0.8 * (1 - probability), abs=0.02)


def test_the_step_of_the_call_goes_before_that_of_the_construction() -> None:
    """A run hands over its own step, and the rate in spikes per second stays."""
    drive = PoissonInput(n=20000, rate_hz=100.0, weight=1.0, dt=0.001, seed=1)
    assert drive.get_current(0).mean() == pytest.approx(0.1, abs=0.01)
    assert drive.get_current(1, dt=0.005).mean() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("rate", [-1.0, float("nan"), float("inf")])
def test_a_rate_that_is_no_rate_is_refused(rate: float) -> None:
    """A negative or unlimited rate, or none at all, is named and refused."""
    with pytest.raises(ValueError, match="rate_hz must be finite and not negative"):
        PoissonInput(n=5, rate_hz=rate, weight=1.0)


def test_an_input_without_a_source_is_refused() -> None:
    """There has to be at least one source."""
    with pytest.raises(ValueError, match="sources must be at least 1, got 0"):
        PoissonInput(n=5, rate_hz=10.0, weight=1.0, sources=0)


def test_a_run_refuses_a_source_with_more_than_one_spike_per_step() -> None:
    """A rate that the step cannot hold is an error, and more sources of a lower rate are none."""
    neurons = Population(StochasticLIFNeuron, 5, label="cells")
    with pytest.raises(ValueError, match="1500.0 spikes per second are more than one in a step"):
        Network(neurons, PoissonInput(n=5, rate_hz=1500.0, weight=1.0)).run(0.01, dt=0.001)
    drive = PoissonInput(n=5, rate_hz=150.0, weight=1.0, sources=10)
    Network(neurons, drive).run(0.01, dt=0.001)
