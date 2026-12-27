# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A new network takes over the clock and the last spikes of an earlier one

"""`Network.continue_from`, `Network.last_spikes` and a current for each neuron."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.network import Network, Population, Projection, SpikeMonitor, TimedArray


def _network(steps: int) -> tuple[Network, Population, Population, SpikeMonitor]:
    """Make two populations with one projection and drive the first.

    Parameters
    ----------
    steps : int
        How many timesteps to run.

    Returns
    -------
    tuple[Network, Population, Population, SpikeMonitor]
        The network, its source and target, and the monitor of the target.
    """
    source, target = Population("WangBuzsakiNeuron", 3), Population("WangBuzsakiNeuron", 2)
    drive = TimedArray(np.tile([0.0, 2.0, 4.0], (1, 1)))
    drive.target = source
    monitor = SpikeMonitor(target)
    projection = Projection(source, target, weight=3.0, topology="all_to_all")
    network = Network(source, target, projection, drive, monitor)
    if steps:
        network.run(steps * 0.001, 0.001, backend="python")
    return network, source, target, monitor


def test_a_row_of_currents_reaches_each_neuron_by_its_own() -> None:
    """A two-dimensional timed array has one row for a timestep, and the last row stays."""
    rows = TimedArray(np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(rows.get_current(0), [1.0, 2.0])
    np.testing.assert_array_equal(rows.get_current(9), [3.0, 4.0])
    _, source, _, _ = _network(1)
    assert source.voltages[0] < source.voltages[1] < source.voltages[2]


def test_a_new_network_continues_the_clock_and_delivers_the_last_spikes() -> None:
    """The first step after the change delivers the spikes, and the time index goes on."""
    network, source, target, monitor = _network(0)
    assert (network.elapsed_steps, network.clock_dt) == (0, None)
    np.testing.assert_array_equal(network.last_spikes(source), [0, 0, 0])
    fired = {source: np.array([1, 0, 1]), target: np.array([0, 1])}
    network.continue_from(40, 0.001, fired)
    np.testing.assert_array_equal(network.last_spikes(source), [1, 0, 1])
    network.run(0.001, 0.001, backend="python")
    silent = _network(1)[2]
    assert (target.voltages > silent.voltages).all()
    assert (network.elapsed_steps, network.clock_dt) == (41, 0.001)
    assert monitor.observed_steps == 41


def test_a_run_that_cannot_be_continued_is_refused() -> None:
    """The clock, the populations and the spikes have to fit the network."""
    network, source, target, _ = _network(0)
    good = {source: np.zeros(3), target: np.zeros(2)}
    for steps, dt in ((0, 0.001), (5, 0.0), (5, float("nan"))):
        with pytest.raises(ValueError, match="no run to continue"):
            network.continue_from(steps, dt, good)
    with pytest.raises(ValueError, match="exactly the populations"):
        network.continue_from(5, 0.001, {source: np.zeros(3)})
    for spikes in (np.zeros(3), np.array([0, 2])):
        with pytest.raises(ValueError, match="needs 2 spikes of 0 or 1"):
            network.continue_from(5, 0.001, good | {target: spikes})
    with pytest.raises(ValueError, match="not in this network"):
        network.last_spikes(Population("WangBuzsakiNeuron", 1))
    network.run(0.002, 0.001, backend="python")
    with pytest.raises(ValueError, match="has run 2 steps of its own"):
        network.continue_from(5, 0.001, good)
