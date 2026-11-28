# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simultaneous events and physical mapping limits

"""Exercise simultaneous inputs through public simulator calls."""

from __future__ import annotations

import itertools
import math
from typing import cast

import numpy as np
import pytest

from sc_neurocore.event_driven import EventDrivenSimulator


@pytest.mark.parametrize("weights", list(itertools.permutations([1.2, -0.8, 0.1])))
def test_simultaneous_excitation_and_inhibition_are_order_independent(
    weights: tuple[float, ...],
) -> None:
    """Net subthreshold input cannot fire before simultaneous inhibition arrives."""
    sim = EventDrivenSimulator(1, [], refractory=0.0)
    sim.inject_current([(2.0, 0, weight) for weight in weights])
    spikes, stats = sim.run(3.0)
    assert spikes == []
    assert sim.membrane_potential[0] == pytest.approx(0.5)
    assert stats.total_events_processed == 3
    assert stats.events_per_spike == 3.0
    assert stats.speedup_vs_clockdriven == 1.0


@pytest.mark.parametrize("order", list(itertools.permutations([2, 0, 1])))
def test_simultaneous_targets_fire_in_neuron_order(order: tuple[int, ...]) -> None:
    """Heap insertion order cannot reorder neurons within a queued time batch."""
    sim = EventDrivenSimulator(3, [], refractory=0.0)
    sim.inject_current([(0.0, neuron, 1.0) for neuron in order])
    assert sim.run(0.0)[0] == [(0.0, 0), (0.0, 1), (0.0, 2)]


def test_one_threshold_decision_per_queued_target_batch() -> None:
    """Several suprathreshold pulses at one time cause one reset and one spike."""
    sim = EventDrivenSimulator(1, [], refractory=0.0, v_reset=-0.5)
    sim.inject_current([(1.0, 0, 2.0), (1.0, 0, 2.0)])
    spikes, stats = sim.run(2.0)
    assert spikes == [(1.0, 0)]
    assert sim.membrane_potential[0] == -0.5
    assert stats.total_events_processed == 2
    assert stats.total_spikes_generated == 1
    assert stats.events_per_spike == 2.0


def test_cancellation_uses_accurate_summation() -> None:
    """Finite cancelling pulses retain the small residual independent of heap ties."""
    sim = EventDrivenSimulator(1, [], threshold=2.0)
    sim.inject_current([(0.0, 0, 1e16), (0.0, 0, 0.25), (0.0, 0, -1e16)])
    assert sim.run(0.0)[0] == []
    assert sim.membrane_potential[0] == 0.25


def test_zero_delay_outputs_form_the_next_causal_wave() -> None:
    """A diamond sums both emitted inputs before the shared target can fire."""
    sim = EventDrivenSimulator(
        4, [(0, 2, 1.2, 0.0), (1, 2, -0.8, 0.0), (2, 3, 2.0, 0.0)], refractory=0.0
    )
    sim.inject_current([(0.0, 1, 1.0), (0.0, 0, 1.0), (0.0, 3, 0.1)])
    spikes, stats = sim.run(0.0)
    assert spikes == [(0.0, 0), (0.0, 1)]
    assert sim.membrane_potential[2] == pytest.approx(0.4)
    assert stats.total_events_processed == 5


def test_zero_delay_causal_order_does_not_sort_across_waves() -> None:
    """An already queued target fires before a lower-ID neuron reached causally."""
    sim = EventDrivenSimulator(3, [(2, 0, 1.0, 0.0)], refractory=0.0)
    sim.inject_current([(0.0, 2, 1.0), (0.0, 1, 1.0)])
    assert sim.run(0.0)[0] == [(0.0, 1), (0.0, 2), (0.0, 0)]


def test_refractory_counts_every_discarded_input() -> None:
    """Discarded batches count raw events and leave reset relaxation intact."""
    sim = EventDrivenSimulator(1, [], refractory=2.0, v_reset=-0.5)
    sim.inject_current([(0.0, 0, 1.0), (1.0, 0, 5.0), (1.0, 0, -2.0), (2.0, 0, 0.1)])
    spikes, stats = sim.run(2.0)
    assert spikes == [(0.0, 0)]
    assert stats.total_events_processed == 4
    assert sim.membrane_potential[0] == pytest.approx(-0.5 * math.exp(-2.0 / 20.0) + 0.1)


def test_exact_times_are_not_merged_by_tolerance() -> None:
    """Adjacent representable times receive separate threshold decisions."""
    later = float(np.nextafter(1.0, math.inf))
    sim = EventDrivenSimulator(1, [], refractory=0.0)
    sim.inject_current([(1.0, 0, 1.0), (later, 0, 1.0)])
    assert sim.run(later)[0] == [(1.0, 0), (later, 0)]


def test_queue_peak_includes_future_outputs_at_the_cutoff() -> None:
    """Raw queue statistics include fan-out retained for a later run."""
    sim = EventDrivenSimulator(4, [(0, i, 0.2, 5.0) for i in range(1, 4)])
    sim.inject_current([(0.0, 0, 1.0)])
    spikes, stats = sim.run(0.0)
    assert spikes == [(0.0, 0)]
    assert stats.total_events_processed == 1
    assert stats.max_queue_size == 3
    _, waiting = sim.run(1.0)
    assert waiting.total_events_processed == 0
    assert waiting.max_queue_size == 3
    _, delivered = sim.run(5.0)
    assert delivered.total_events_processed == 3


def test_numpy_neuron_count_and_ids_are_supported() -> None:
    """NumPy integer identifiers preserve the public integer input contract."""
    sim = EventDrivenSimulator(
        cast(int, np.int64(2)), [(cast(int, np.int64(0)), cast(int, np.int64(1)), 0.2, 0.0)]
    )
    sim.inject_spikes([(0.0, cast(int, np.int64(0)))])
    assert sim.run(0.0)[1].total_events_processed == 1


def test_same_time_causal_input_does_not_decay_the_target_twice() -> None:
    """A later causal wave adds to an earlier subthreshold update at the same time."""
    sim = EventDrivenSimulator(2, [(0, 1, 0.8, 0.0)], refractory=0.0)
    sim.inject_current([(2.0, 1, 0.2), (2.0, 0, 1.0)])
    spikes, stats = sim.run(2.0)
    assert spikes == [(2.0, 0), (2.0, 1)]
    assert stats.total_events_processed == 3
