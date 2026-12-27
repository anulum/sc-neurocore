# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's spike-train distances against the Python functions

"""The spike-train distances of the compiled engine against the Python functions of the same name."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()

STEPS = 1501


def _times(rng: np.random.Generator, spikes: int) -> np.ndarray[Any, Any]:
    """Draw spike times in no order, some of them before 0 s and after 2 s."""
    return rng.uniform(-0.2, 2.2, spikes)


def _binary(rng: np.random.Generator, rate: float) -> np.ndarray[Any, Any]:
    """Draw a train with a spike in each step with the given probability."""
    return (rng.random(STEPS) < rate).astype(np.int32)


def _same(got: object, wanted: object) -> None:
    """Compare two results up to rounding, NaN with NaN."""
    np.testing.assert_allclose(np.asarray(got), np.asarray(wanted), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("spikes", [(0, 0), (0, 5), (1, 1), (1, 9), (12, 20), (40, 3)])
def test_spike_times_have_the_distances_of_python(spikes: tuple[int, int]) -> None:
    """Silent, sparse and dense trains agree in every measure that takes spike times."""
    rng = np.random.default_rng([3, *spikes])
    a, b = (_times(rng, count) for count in spikes)
    window = (0.0, 2.0)
    for name in (
        "spike_distance",
        "spike_sync",
        "adaptive_spike_distance",
        "earth_movers_distance",
    ):
        python = getattr(spike_stats, name)(a, b, *window)
        _same(getattr(engine, f"py_{name}")(a, b, *window), python)
    for name in ("spike_profile", "spike_sync_profile"):
        python = getattr(spike_stats, name)(a, b, 7, *window)
        _same(getattr(engine, f"py_{name}")(a, b, 7, *window), python)
    for threshold in (0.0, 0.25, 3.0):
        _same(
            engine.py_adaptive_spike_distance(a, b, *window, threshold=threshold),
            spike_stats.adaptive_spike_distance(a, b, *window, threshold=threshold),
        )
    _same(
        engine.py_hunter_milton_similarity(a, b, tau=0.03),
        spike_stats.hunter_milton_similarity(a, b, tau=0.03),
    )
    for cost in (0.0, 3.0, 1000.0):
        _same(
            engine.py_victor_purpura_distance(np.sort(a), np.sort(b), cost),
            spike_stats.victor_purpura_distance(np.sort(a), np.sort(b), cost),
        )


@pytest.mark.parametrize("rates", [(0.0, 0.0), (0.0, 0.01), (0.001, 0.02), (0.05, 0.02)])
def test_binary_trains_have_the_distances_of_python(rates: tuple[float, float]) -> None:
    """Silent, sparse and dense trains agree in every measure that takes one value per step."""
    rng = np.random.default_rng([5, *(int(1000 * rate) for rate in rates)])
    a, b = (_binary(rng, rate) for rate in rates)
    b = b[:-1]
    _same(engine.py_isi_distance(a, b), spike_stats.isi_distance(a, b))
    _same(engine.py_isi_profile(a, b, n_bins=9), spike_stats.isi_profile(a, b, n_bins=9))
    for tau_ms in (0.0, 2.0, 35.0):
        python = spike_stats.van_rossum_distance(a, b, tau_ms=tau_ms)
        _same(engine.py_van_rossum_distance(a, b, tau_ms=tau_ms), python)
    for sigma_ms in (0.4, 5.0, 7.8):
        python = spike_stats.schreiber_similarity(a, b, sigma_ms=sigma_ms)
        _same(engine.py_schreiber_similarity(a, b, sigma_ms=sigma_ms), python)


@pytest.mark.parametrize("metric", ["spike_distance", "spike_sync", "victor_purpura"])
def test_the_matrix_has_the_distances_of_python(metric: str) -> None:
    """Every pair of four trains agrees for each metric; no train gives an empty matrix."""
    rng = np.random.default_rng(7)
    trains = [_times(rng, count) for count in (0, 3, 8, 15)]
    python = spike_stats.spike_distance_matrix(trains, metric, 0.0, 2.0)
    _same(engine.py_spike_distance_matrix(trains, metric, 0.0, 2.0), python)
    _same(
        engine.py_spike_distance_matrix([], metric), spike_stats.spike_distance_matrix([], metric)
    )
    _same(
        engine.py_multi_neuron_victor_purpura(trains, 5.0),
        spike_stats.multi_neuron_victor_purpura(trains, 5.0),
    )


def test_spike_distance_has_the_value_of_spiky() -> None:
    """The value of the authors' program SPIKY, from the tests of PySpike."""
    a, b = np.array([0.0, 2.0, 5.0, 8.0]), np.array([9.0, 0.0, 1.0, 5.0])
    got = engine.py_spike_distance(a, b, 0.0, 10.0)
    assert got == pytest.approx(0.186309523809523814, abs=1e-14)


def test_input_that_python_answers_is_answered_alike() -> None:
    """A recording without an end has pairs, silent trains move nothing, NaN gives NaN."""
    a, b = np.array([0.1, 0.5]), np.array([0.11, 0.8, np.nan])
    _same(
        engine.py_spike_sync(a, b[:2], 0.0, np.inf), spike_stats.spike_sync(a, b[:2], 0.0, np.inf)
    )
    _same(engine.py_earth_movers_distance(a, b), spike_stats.earth_movers_distance(a, b))
    _same(engine.py_earth_movers_distance(a, b, 1.0, 1.0), 0.0)
    assert spike_stats.earth_movers_distance(a, b, 1.0, 1.0) == 0.0
    for silent in ((a, a[:0]), (a[:0], a)):
        assert np.isnan(engine.py_earth_movers_distance(*silent))
        assert np.isnan(spike_stats.earth_movers_distance(*silent))
    assert np.isnan(engine.py_adaptive_spike_distance(a, b[:2], threshold=np.nan))
    assert np.isnan(spike_stats.adaptive_spike_distance(a, b[:2], threshold=np.nan))


def test_input_that_python_refuses_is_refused_with_its_message() -> None:
    """Times, recordings, bins, widths and metrics without a meaning raise the same error."""
    a, train = np.array([0.1, 0.4, 0.6, 0.7]), np.ones(4, dtype=np.int32)
    nan = np.array([np.nan])
    calls: list[tuple[str, tuple[Any, ...]]] = [
        ("hunter_milton_similarity", (a, nan)),
        ("spike_profile", (a, a, 0)),
        ("spike_profile", (a, a, 5, 0.0, np.inf)),
        ("spike_sync_profile", (a, a, 0)),
        ("spike_sync_profile", (a, a, 5, 0.0, np.inf)),
        ("spike_distance", (a, a, 0.0, np.inf)),
        ("spike_distance", (a, a, -np.inf, 1.0)),
        ("earth_movers_distance", (a, a, 1.0, 0.0)),
        ("earth_movers_distance", (a, a, 0.0, np.inf)),
        ("earth_movers_distance", (a, a, 0.0, 1.0, 0)),
        ("isi_profile", (train, train, 0.001, 0)),
        ("isi_distance", (train[:1], train[:1])),
        ("isi_distance", (train, train, 0.0)),
        ("schreiber_similarity", (train, train, 0.001, -1.0)),
        ("schreiber_similarity", (train, train, 0.0, 5.0)),
        ("spike_distance_matrix", ([a, a], "isi_distance")),
        ("spike_distance_matrix", ([], "")),
        ("spike_distance_matrix", ([a, a], "spike_sync", 1.0, 0.0)),
    ]
    for name in ("spike_distance", "spike_sync", "adaptive_spike_distance"):
        calls += [(name, (a, nan)), (name, (a, a, 1.0, 1.0)), (name, (a, a, 0.0, np.nan))]
    for name, arguments in calls:
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(*arguments)
        with pytest.raises(ValueError) as got:
            getattr(engine, f"py_{name}")(*arguments)
        assert str(got.value) == str(python.value)


def test_arrays_with_gaps_are_refused() -> None:
    """The engine reads contiguous arrays only."""
    a, train = np.array([0.1, 0.4, 0.6, 0.7]), np.ones(4, dtype=np.int32)
    for name in (
        "victor_purpura_distance",
        "spike_distance",
        "spike_sync",
        "spike_profile",
        "spike_sync_profile",
        "adaptive_spike_distance",
        "hunter_milton_similarity",
        "earth_movers_distance",
    ):
        with pytest.raises(ValueError, match="times_b must be contiguous"):
            getattr(engine, f"py_{name}")(a, a[::2])
    for name in ("van_rossum_distance", "isi_distance", "isi_profile", "schreiber_similarity"):
        with pytest.raises(ValueError, match="train_a must be contiguous"):
            getattr(engine, f"py_{name}")(train[::2], train)
    for name in ("spike_distance_matrix", "multi_neuron_victor_purpura"):
        with pytest.raises(ValueError, match="spike_times_list must be contiguous"):
            getattr(engine, f"py_{name}")([a, a[::2]])
