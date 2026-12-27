# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Coincidences, assemblies and chains in groups of spike trains

"""Unitary events, cell assemblies and chains of delays in groups whose structure is planted."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    cell_assembly_detection,
    synfire_chain_detection,
    unitary_events,
)


def poisson_group(n: int, steps: int, probability: float, seed: int) -> list[np.ndarray[Any, Any]]:
    """Return independent trains with this probability of a spike in each step."""
    return list((np.random.default_rng(seed).random((n, steps)) < probability).astype(np.int8))


def add_together(
    trains: list[np.ndarray[Any, Any]], neurons: list[int], times: np.ndarray[Any, Any]
) -> None:
    """Add a spike of every named neuron at each of these steps."""
    for neuron in neurons:
        trains[neuron][times] = 1


def two_trains(coincidences: int) -> list[np.ndarray[Any, Any]]:
    """Return two trains, each active in 40 of 100 steps, that share this number of steps."""
    first, second = np.zeros((2, 100), dtype=np.int8)
    first[:40] = 1
    second[40 - coincidences : 80 - coincidences] = 1
    return [first, second]


class TestUnitaryEvents:
    """Coincidences of all trains against the Poisson law of independent ones."""

    def test_as_many_as_expected_are_no_events(self) -> None:
        """Two trains that are active in 40 of 100 bins meet 16 times by chance."""
        assert unitary_events(two_trains(16), bin_size=1) == []

    @pytest.mark.parametrize("coincidences", [20, 24, 28])
    def test_the_level_is_the_tail_of_the_poisson_law(self, coincidences: int) -> None:
        """All coincidences are events above P(X >= n) for a mean of 16, and none below."""
        fewer = sum(math.exp(-16) * 16**k / math.factorial(k) for k in range(coincidences))
        chance = 1 - fewer
        trains = two_trains(coincidences)
        shared = list(range(40 - coincidences, 40))
        assert unitary_events(trains, bin_size=1, alpha=1.001 * chance) == shared
        assert unitary_events(trains, bin_size=1, alpha=0.999 * chance) == []

    def test_a_bin_needs_all_trains(self) -> None:
        """Three trains meet in bins 2 and 7; two of them alone in bin 5 do not count."""
        trains = list(np.zeros((3, 1000), dtype=np.int8))
        trains[0][[10, 25, 35]] = 1
        trains[1][[12, 29, 39]] = 1
        trains[2][[14, 36]] = 1
        assert unitary_events(trains, bin_size=5) == [2, 7]

    def test_independent_trains_rarely_have_events(self) -> None:
        """At a level of 5 % at most 5 % of independent pairs have unitary events."""
        found = [bool(unitary_events(poisson_group(2, 2000, 0.02, seed))) for seed in range(400)]
        # Three standard deviations of a share of 400.
        assert np.mean(found) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 400)

    def test_one_train_has_no_coincidences(self) -> None:
        """A single train and a silent partner give no events."""
        train = np.ones(50, dtype=np.int8)
        assert unitary_events([train]) == []
        assert unitary_events([train, np.zeros(50, dtype=np.int8)]) == []


class TestCellAssemblies:
    """Groups of neurons with planted common spikes in a background of independent ones."""

    def test_three_of_ten_neurons(self) -> None:
        """Three identical trains among ten are the only assembly."""
        trains = poisson_group(10, 20000, 0.02, seed=0)
        trains[4] = trains[1].copy()
        trains[7] = trains[1].copy()
        assert cell_assembly_detection(trains) == [[1, 4, 7]]

    def test_two_assemblies_of_one_strength_come_apart(self) -> None:
        """Eigenvectors mix two equal assemblies; the independent components do not."""
        trains = poisson_group(12, 20000, 0.01, seed=1)
        times = np.random.default_rng(2).permutation(20000)
        add_together(trains, [0, 1, 2, 3], times[:150])
        add_together(trains, [6, 7, 8, 9], times[150:300])
        assert cell_assembly_detection(trains) == [[0, 1, 2, 3], [6, 7, 8, 9]]

    def test_a_neuron_can_belong_to_two_assemblies(self) -> None:
        """Neuron 3 takes part in both groups and is named in both."""
        trains = poisson_group(20, 20000, 0.01, seed=3)
        times = np.random.default_rng(4).permutation(20000)
        add_together(trains, [0, 1, 2, 3], times[:200])
        add_together(trains, [3, 4, 5, 6], times[200:400])
        assert cell_assembly_detection(trains) == [[0, 1, 2, 3], [3, 4, 5, 6]]

    def test_a_neuron_that_falls_silent_is_no_member(self) -> None:
        """A train without spikes in the bins of the assembly has a large but negative weight."""
        trains = poisson_group(8, 10000, 0.01, seed=5)
        shared = trains[0].copy()
        trains[1], trains[2] = shared.copy(), shared.copy()
        in_bin = np.repeat(shared.reshape(-1, 5).any(axis=1), 5)
        trains[3] = np.where(in_bin, 0, 1).astype(np.int8)
        assert cell_assembly_detection(trains) == [[0, 1, 2]]

    def test_the_threshold_counts_in_weights_of_an_even_pattern(self) -> None:
        """Four equal members among sixteen neurons have twice the weight of an even pattern."""
        trains = poisson_group(16, 40000, 0.02, seed=6)
        for neuron in (1, 2, 3):
            trains[neuron] = trains[0].copy()
        assert cell_assembly_detection(trains, threshold=1.9) == [[0, 1, 2, 3]]
        assert cell_assembly_detection(trains, threshold=2.1) == []

    def test_independent_and_silent_trains_are_no_assembly(self) -> None:
        """Independent trains stay below the bound, also beside a train without a spike."""
        trains = poisson_group(8, 10000, 0.02, seed=7)
        trains[2][:] = 0
        assert cell_assembly_detection(trains) == []

    def test_two_trains_are_too_few(self) -> None:
        """An assembly needs at least three trains to be looked for."""
        assert cell_assembly_detection([np.ones(50, dtype=np.int8)] * 2) == []

    def test_more_trains_than_bins_are_refused(self) -> None:
        """The bound for independent trains needs more bins than trains."""
        with pytest.raises(ValueError, match="^needs more bins than trains, got 10 bins for 10"):
            cell_assembly_detection(poisson_group(10, 50, 0.1, seed=8))


class TestChainsOfDelays:
    """Neurons that follow each other at planted delays."""

    @staticmethod
    def chain(order: list[int], delays: list[int]) -> list[np.ndarray[Any, Any]]:
        """Return five trains with a background of 5 Hz in which these neurons follow each other."""
        trains = poisson_group(5, 20000, 0.005, seed=9)
        times = np.random.default_rng(10).choice(19000, size=100, replace=False)
        for neuron, delay in zip(order, np.cumsum([0, *delays])):
            trains[neuron][times + delay] = 1
        return trains

    @pytest.mark.parametrize("order", [[2, 0, 3], [0, 1, 2, 3], [3, 1, 0, 4, 2]])
    def test_a_chain_is_found_once_and_in_order(self, order: list[int]) -> None:
        """The numbers of the neurons do not matter, and no part of the chain is listed again."""
        trains = self.chain(order, [3, 5, 4, 6][: len(order) - 1])
        assert synfire_chain_detection(trains) == [order]

    def test_a_link_can_be_too_slow(self) -> None:
        """A delay of 30 ms is beyond 20 ms and within 40 ms."""
        trains = self.chain([0, 1, 2], [5, 30])
        assert synfire_chain_detection(trains) == []
        assert synfire_chain_detection(trains, max_delay_ms=40.0) == [[0, 1, 2]]

    def test_the_time_step_turns_delays_into_milliseconds(self) -> None:
        """Delays of 3 and 5 steps are 6 and 10 ms at steps of 2 ms."""
        trains = self.chain([2, 0, 3], [3, 5])
        assert synfire_chain_detection(trains, dt=0.002, max_delay_ms=10.0) == [[2, 0, 3]]
        assert synfire_chain_detection(trains, dt=0.002, max_delay_ms=9.0) == []

    def test_independent_trains_have_no_chain(self) -> None:
        """A chain of three needs two links, and one link has a chance of 1 % at most."""
        groups = [poisson_group(5, 2000, 0.02, seed) for seed in range(40)]
        assert [synfire_chain_detection(group) for group in groups] == [[]] * 40

    def test_too_little_to_look_at(self) -> None:
        """Too few trains, trains of one step and delays below one step give no chain."""
        trains = self.chain([0, 1, 2], [3, 5])
        assert synfire_chain_detection(trains[:2]) == []
        assert synfire_chain_detection([train[:1] for train in trains]) == []
        assert synfire_chain_detection(trains, max_delay_ms=0.5) == []


@pytest.mark.parametrize("function", [unitary_events, synfire_chain_detection])
@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, math.nan])
def test_a_level_outside_zero_and_one_is_refused(function: Any, alpha: float) -> None:
    """Significance levels are probabilities strictly between 0 and 1."""
    with pytest.raises(ValueError, match="^alpha must lie between 0 and 1"):
        function(two_trains(16), alpha=alpha)
