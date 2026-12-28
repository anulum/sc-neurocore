# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Population wrapper of the Fisher-Posner neuron

"""The wrapper gives integer spikes, shares pools by size and resets to its own start."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from sc_neurocore.quantum_cognition.fisher_posner import (
    HybridFisherPosnerLIF,
    HybridFisherPosnerLIFNeuron,
)
from sc_neurocore.quantum_cognition.spin_pool import SpinPoolMPS


def test_the_wrapper_spikes_like_the_neuron_it_wraps() -> None:
    """Each step gives 0 or 1, and the voltage follows the wrapped model."""
    wrapped = HybridFisherPosnerLIFNeuron(n_sites=8)
    plain = HybridFisherPosnerLIF(0, SpinPoolMPS(n_sites=8))
    spikes = []
    for _ in range(200):
        spike = wrapped.step(50.0)
        voltage, fired = plain.step(50.0)
        assert (type(spike), spike, wrapped.v) == (int, int(fired), voltage)
        spikes.append(spike)
    assert 0 < sum(spikes) < 200


def test_neurons_share_the_pool_of_their_size_and_take_its_sites_in_turn() -> None:
    """A second size gets a pool of its own, whatever was built before in the process."""
    three = [HybridFisherPosnerLIFNeuron(n_sites=3) for _ in range(4)]
    five = HybridFisherPosnerLIFNeuron(n_sites=5)
    assert [neuron.spin_pool.n_sites for neuron in (*three, five)] == [3, 3, 3, 3, 5]
    assert all(neuron.spin_pool is three[0].spin_pool for neuron in three)
    sites = [neuron.get_state()["neuron_id"] for neuron in three]
    assert [(site - sites[0]) % 3 for site in sites] == [0, 1, 2, 0]


@pytest.mark.parametrize("reset", ["reset", "reset_state"])
def test_a_reset_returns_to_the_initial_state(reset: str) -> None:
    """The resource goes back to its own start, which is not always 1."""
    neuron = HybridFisherPosnerLIFNeuron(atp_initial=0.3, v_rest=-68.0)
    start = neuron.get_state()
    first = [neuron.step(50.0) for _ in range(300)]
    assert neuron.get_state()["atp_level"] != start["atp_level"]
    getattr(neuron, reset)()
    assert neuron.get_state() == start
    assert [neuron.step(50.0) for _ in range(300)] == first


def test_the_wrapper_exposes_its_potentials() -> None:
    """The voltage can be set to a finite value; the parameters are readable."""
    neuron = HybridFisherPosnerLIFNeuron()
    assert (neuron.v, neuron.v_rest, neuron.v_threshold) == (-70.0, -70.0, -50.0)
    neuron.v = -55.0
    assert neuron.v == -55.0
    with pytest.raises(ValueError, match="v must be finite"):
        neuron.v = float("inf")
    assert neuron.v == -55.0
    assert repr(neuron).startswith("HybridFisherPosnerLIFNeuron(HybridFisherPosnerLIF(id=")


@pytest.mark.parametrize("n_sites", [0, -2])
def test_a_pool_without_sites_is_refused_every_time(n_sites: int) -> None:
    """A refused size leaves no pool behind for the next neuron."""
    for _ in range(2):
        with pytest.raises(ValueError, match="n_sites must be >= 1"):
            HybridFisherPosnerLIFNeuron(n_sites=n_sites)


def test_the_size_of_a_pool_is_a_whole_number_of_any_integer_type() -> None:
    """A NumPy integer names the same pool as an int, and a refused size leaves the pool usable."""
    sizes: list[Any] = [np.int64(6), np.int64(6), 6]
    neurons = [HybridFisherPosnerLIFNeuron(n_sites=size) for size in sizes]
    assert all(neuron.spin_pool is neurons[0].spin_pool for neuron in neurons)
    with pytest.raises(TypeError, match="float"):
        HybridFisherPosnerLIFNeuron(n_sites=cast(Any, 6.0))
    assert HybridFisherPosnerLIFNeuron(n_sites=6).spin_pool is neurons[0].spin_pool
