# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's measures of groups of trains against the Python functions

"""Connectivity, unitary events, assemblies and chains of the engine against the Python functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _group(neurons: int, steps: int, probability: float, seed: int) -> list[np.ndarray[Any, Any]]:
    """Draw independent trains with this probability of a spike in each step."""
    rng = np.random.default_rng(seed)
    return list((rng.random((neurons, steps)) < probability).astype(np.int32))


def _assemblies(seed: int) -> list[np.ndarray[Any, Any]]:
    """Draw twenty trains in which two groups with a common neuron fire together 200 times."""
    trains = _group(20, 20000, 0.01, seed)
    times = np.random.default_rng(seed + 100).permutation(20000)
    for neurons, together in (([0, 1, 2, 3], times[:200]), ([3, 4, 5, 6], times[200:400])):
        for neuron in neurons:
            trains[neuron][together] = 1
    return trains


def _chain(order: list[int], delays: list[int], seed: int) -> list[np.ndarray[Any, Any]]:
    """Draw five trains in which these neurons follow each other 100 times."""
    trains = _group(5, 20000, 0.005, seed)
    times = np.random.default_rng(seed + 100).choice(19000, size=100, replace=False)
    for neuron, delay in zip(order, np.cumsum([0, *delays]), strict=True):
        trains[neuron][times + delay] = 1
    return trains


@pytest.mark.parametrize(
    ("max_lag_ms", "dt"), [(20.0, 0.001), (0.0, 0.001), (0.3, 0.0001), (500.0, 0.001)]
)
def test_the_connectivity_has_the_values_of_python(max_lag_ms: float, dt: float) -> None:
    """Trains of several lengths, a silent one and lags beyond the trains give the same matrix."""
    trains = _group(4, 400, 0.1, seed=1)
    trains[1] = trains[1][:300]
    trains[2][:] = 0
    got = engine.py_functional_connectivity(trains, max_lag_ms, dt)
    python = spike_stats.functional_connectivity(trains, max_lag_ms, dt)
    np.testing.assert_allclose(got, python, rtol=1e-10, atol=1e-14)
    assert engine.py_functional_connectivity(trains[:1], -1.0, 0.0).tolist() == [[1.0]]
    assert engine.py_functional_connectivity([]).shape == (0, 0)


@pytest.mark.parametrize("bin_size", [1, 5, 7, 3000])
def test_unitary_events_are_the_bins_of_python(bin_size: int) -> None:
    """Pairs and triples with and without common spikes have the same events at every level."""
    lists = 0
    for seed in range(30):
        trains = _group(2 + seed % 2, 2000, 0.02, seed)
        for train in trains:
            train[np.arange(seed % 10) * 190 + 7] = 1
        trains[0] = trains[0][:1990]
        for alpha in (1e-9, 0.01, 0.05, 0.5):
            got = engine.py_unitary_events(trains, bin_size, alpha).tolist()
            assert got == spike_stats.unitary_events(trains, bin_size, alpha)
            lists += bool(got)
    assert (lists == 0) == (bin_size == 3000)


def test_assemblies_have_the_members_of_python() -> None:
    """Two overlapping assemblies come apart, and all thresholds and bins name the same members."""
    for seed in range(4):
        trains = _assemblies(seed)
        assert engine.py_cell_assembly_detection(trains) == [[0, 1, 2, 3], [3, 4, 5, 6]]
        for bin_size, threshold in ((5, 0.5), (5, 1.5), (1, 1.0), (20, 1.0)):
            python = spike_stats.cell_assembly_detection(trains, bin_size, threshold)
            assert engine.py_cell_assembly_detection(trains, bin_size, threshold) == python


@pytest.mark.parametrize("order", [[2, 0, 3], [0, 1, 2, 3], [3, 1, 0, 4, 2]])
def test_chains_are_those_of_python(order: list[int]) -> None:
    """Planted chains are found in their order, and every limit gives the lists of Python."""
    trains = _chain(order, [3, 5, 4, 6][: len(order) - 1], seed=9)
    trains[4] = trains[4][:19990]
    assert engine.py_synfire_chain_detection(trains) == [order]
    for limits in ((0.001, 4.0), (0.002, 10.0), (0.001, 0.5), (0.001, 20.0, 2), (0.001, 20.0, 1)):
        python = spike_stats.synfire_chain_detection(trains, *limits)
        assert engine.py_synfire_chain_detection(trains, *limits) == python
    for alpha in (0.5, 0.999):
        python = spike_stats.synfire_chain_detection(trains, min_chain_length=2, alpha=alpha)
        got = engine.py_synfire_chain_detection(trains, min_chain_length=2, alpha=alpha)
        assert got == python


def test_groups_without_a_structure_agree() -> None:
    """Independent, silent and too few trains give what Python gives."""
    for seed in range(10):
        trains = _group(6, 2000, 0.02, seed)
        trains[seed % 6][:] = 0
        assert engine.py_cell_assembly_detection(trains) == []
        chains = spike_stats.synfire_chain_detection(trains, min_chain_length=2, alpha=0.9)
        assert engine.py_synfire_chain_detection(trains, min_chain_length=2, alpha=0.9) == chains
    assert engine.py_unitary_events(trains[:1]).tolist() == []
    assert engine.py_cell_assembly_detection(trains[:2]) == []
    assert engine.py_synfire_chain_detection(trains[:2]) == []
    assert engine.py_synfire_chain_detection([train[:1] for train in trains]) == []


def test_unusable_input_is_refused_with_the_message_of_python() -> None:
    """Levels, bins, durations and trains without a meaning give the same error."""
    trains = _group(3, 50, 0.3, seed=2)
    calls: list[tuple[str, tuple[float, ...]]] = [
        ("functional_connectivity", (20.0, 0.0)),
        ("functional_connectivity", (-1.0, 0.001)),
        ("unitary_events", (5, 0.0)),
        ("unitary_events", (5, 1.0)),
        ("unitary_events", (0, 0.05)),
        ("unitary_events", (-5, 0.05)),
        ("cell_assembly_detection", (0, 1.0)),
        ("cell_assembly_detection", (25, 1.0)),
        ("synfire_chain_detection", (0.001, 20.0, 3, 1.5)),
    ]
    for name, arguments in calls:
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(trains, *arguments)
        with pytest.raises(ValueError) as rust:
            getattr(engine, f"py_{name}")(trains, *arguments)
        assert str(rust.value) == str(python.value)
    for function in (engine.py_synfire_chain_detection, spike_stats.synfire_chain_detection):
        with pytest.raises(ValueError, match="^cannot count steps of"):
            function(trains, 0.001, -1.0)
    for name in dict(calls):
        with pytest.raises(ValueError, match="^trains must be contiguous"):
            getattr(engine, f"py_{name}")([train[::2] for train in trains])
