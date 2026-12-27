# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's bursts, onsets and rate changes against the Python functions

"""Bursts, latency, onset and rate changes of the compiled engine against the Python functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _train(seed: int, steps: int, probability: float) -> np.ndarray[Any, Any]:
    """Draw a train whose probability of a spike is five times as high in its second half."""
    chance = np.where(np.arange(steps) < steps // 2, probability, 5.0 * probability)
    return (np.random.default_rng(seed).random(steps) < chance).astype(np.int32)


@pytest.mark.parametrize("seed", [2, 13, 41])
@pytest.mark.parametrize(
    ("dt", "max_isi_ms", "min_spikes"),
    [(0.001, 10.0, 3), (0.001, 3.0, 2), (1e-4, 0.7, 4), (0.002, np.inf, 1), (0.0, 1.0, 3)],
)
def test_bursts_have_the_values_of_python(
    seed: int, dt: float, max_isi_ms: float, min_spikes: int
) -> None:
    """Random trains have the same bursts, with limits that many intervals just reach."""
    train = _train(seed, 5000, 0.05)
    python = spike_stats.burst_detection(train, dt, max_isi_ms, min_spikes)
    got = engine.py_burst_detection(train, dt, max_isi_ms, min_spikes)
    assert len(python) > 0
    assert got == python


@pytest.mark.parametrize("spikes", [[], [4], [4, 5]])
def test_too_few_spikes_give_no_burst(spikes: list[int]) -> None:
    """Fewer spikes than a burst needs give an empty list in both languages."""
    train = np.zeros(20, dtype=np.int32)
    train[spikes] = 1
    assert engine.py_burst_detection(train) == spike_stats.burst_detection(train) == []


def test_the_latency_has_the_value_of_python() -> None:
    """The first spike is at step 42; a silent train and an empty one have none."""
    train = np.zeros(100, dtype=np.int32)
    assert np.isnan(engine.py_first_spike_latency(train))
    assert np.isnan(spike_stats.first_spike_latency(train))
    assert np.isnan(engine.py_first_spike_latency(train[:0]))
    train[[42, 70]] = 1
    assert engine.py_first_spike_latency(train, 0.002) == pytest.approx(0.084)
    assert spike_stats.first_spike_latency(train, 0.002) == pytest.approx(0.084)


@pytest.mark.parametrize("threshold_sigma", [0.5, 2.9, 3.3])
@pytest.mark.parametrize("baseline_steps", [50, 100, 333, 5000])
def test_the_onset_has_the_value_of_python(baseline_steps: int, threshold_sigma: float) -> None:
    """Random counts agree for short, long and too long baselines."""
    counts = np.random.default_rng(29).poisson(0.3, 4000).astype(np.int32)
    python = spike_stats.response_onset(counts, baseline_steps, 0.002, threshold_sigma)
    got = engine.py_response_onset(counts, baseline_steps, 0.002, threshold_sigma)
    assert np.isnan(python) == (baseline_steps == 5000)
    assert got == pytest.approx(python, nan_ok=True)


def test_a_spike_at_the_limit_is_no_onset() -> None:
    """Ten spikes in a hundred steps put the limit at 0.1 + 3 * 0.3 = 1, wherever they are."""
    rng = np.random.default_rng(5)
    for _ in range(100):
        train = np.zeros(101, dtype=np.int32)
        train[rng.choice(100, 10, replace=False)] = 1
        train[100] = 1
        assert np.isnan(engine.py_response_onset(train))


@pytest.mark.parametrize("seed", [7, 19, 83])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"bin_size": 20, "threshold": 4.0},
        {"bin_size": 25, "allowance": 0.0, "baseline_bins": 10},
        {"bin_size": 100, "threshold": 1.0, "allowance": 1.0, "baseline_bins": 2},
    ],
)
def test_rate_changes_have_the_values_of_python(seed: int, options: dict[str, Any]) -> None:
    """Trains with one step of the rate give the same bins, with the same defaults."""
    train = _train(seed, 10_000, 0.05)
    python = spike_stats.change_point_detection(train, **options)
    assert len(python) > 0
    assert engine.py_change_point_detection(train, **options).tolist() == python


def test_rate_changes_are_dated_to_their_first_bin() -> None:
    """Counts of 4 and 6 rise to 14 and 16 in bin 20 and fall back in bin 60."""
    counts = [4, 6] * 10 + [14, 16] * 20 + [4, 6] * 20
    train = np.concatenate([np.arange(20) < count for count in counts]).astype(np.int32)
    assert engine.py_change_point_detection(train, bin_size=20).tolist() == [20, 60]


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("burst_detection", {"dt": -0.5}),
        ("burst_detection", {"dt": np.inf}),
        ("change_point_detection", {"bin_size": 0}),
        ("change_point_detection", {"bin_size": 50}),
        ("change_point_detection", {"bin_size": 5000}),
        ("change_point_detection", {"bin_size": 10, "baseline_bins": 1}),
        ("change_point_detection", {"bin_size": 10, "baseline_bins": 100}),
    ],
)
def test_the_engine_refuses_what_python_refuses(name: str, options: dict[str, Any]) -> None:
    """Steps, bins and baselines that cannot be used have the message of Python."""
    train = _train(3, 1000, 0.1)
    with pytest.raises(ValueError) as python:
        getattr(spike_stats, name)(train, **options)
    with pytest.raises(ValueError) as refused:
        getattr(engine, f"py_{name}")(train, **options)
    assert str(refused.value) == str(python.value)


@pytest.mark.parametrize(
    "name",
    ["burst_detection", "first_spike_latency", "response_onset", "change_point_detection"],
)
def test_an_array_with_gaps_in_memory_is_refused(name: str) -> None:
    """The engine reads a train without a copy, so every second step of one is no input."""
    with pytest.raises(ValueError, match="binary_train must be contiguous"):
        getattr(engine, f"py_{name}")(_train(3, 1000, 0.1)[::2])
