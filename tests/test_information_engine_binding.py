# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's information measures against the Python functions

"""Mutual information, transfer entropy and word entropies of the engine against Python."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import information
from tests.engine_requirement import require_engine

engine = require_engine()


def _coupled_trains(steps: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Draw a train and a second one that follows it ten steps later in half of the cases."""
    rng = np.random.default_rng(steps)
    source = (rng.random(steps) < 0.1).astype(np.int32)
    own = rng.random(steps) < 0.05
    followed = np.roll(source, 10) * (rng.random(steps) < 0.5)
    return source, np.maximum(own, followed).astype(np.int32)


def _assert_same(got: float, python: float) -> None:
    """Compare two results to the last digits; NaN must be so in both."""
    assert got == pytest.approx(python, rel=1e-10, abs=1e-12, nan_ok=True)


@pytest.mark.parametrize("bin_size", [1, 3, 10, 5000])
@pytest.mark.parametrize("steps", [0, 1, 30, 4000])
def test_information_between_trains_has_the_values_of_python(steps: int, bin_size: int) -> None:
    """Trains of equal and of different lengths agree in both directions and at several lags."""
    a, b = _coupled_trains(steps)
    for one, other in ((a, b), (b, a), (a, b[: steps // 2])):
        python = information.mutual_information(one, other, bin_size)
        _assert_same(engine.py_mutual_information(one, other, bin_size), python)
        for lag in (1, 2, 10):
            python = information.transfer_entropy(one, other, bin_size, lag)
            _assert_same(engine.py_transfer_entropy(one, other, bin_size, lag), python)


@pytest.mark.parametrize("bin_size", [1, 4, 10])
@pytest.mark.parametrize("word_length", [1, 2, 4, 64])
def test_word_entropies_have_the_values_of_python(word_length: int, bin_size: int) -> None:
    """The entropy of all words and that over repeats agree, also for too short trains."""
    for steps in (0, 3, 130, 4001):
        train, _ = _coupled_trains(steps)
        python = information.spike_train_entropy(train, bin_size, word_length)
        _assert_same(engine.py_spike_train_entropy(train, bin_size, word_length), python)
        for trials in (2, 7, 10):
            python = information.noise_entropy(train, trials, bin_size, word_length)
            _assert_same(engine.py_noise_entropy(train, trials, bin_size, word_length), python)


def test_stimulus_specific_information_has_the_values_of_python() -> None:
    """Each stimulus has its own value, in the order of the stimuli."""
    rng = np.random.default_rng(3)
    stimuli = rng.integers(-3, 4, 500)
    counts = rng.poisson(stimuli + 4.0).astype(np.float64)
    got = engine.py_stimulus_specific_information(counts, stimuli)
    python = information.stimulus_specific_information(counts, stimuli)
    assert got.shape == (7,)
    np.testing.assert_allclose(got, python, rtol=1e-12)
    assert engine.py_stimulus_specific_information(counts[:0], stimuli[:0]).shape == (0,)
    with pytest.raises(ValueError, match="must hold one entry per trial"):
        engine.py_stimulus_specific_information(counts[:-1], stimuli)


@pytest.mark.parametrize("k", [1, 3, 10])
def test_neighbour_estimate_has_the_values_of_python(k: int) -> None:
    """Between samples without repeats the noise changes no neighbour, so all digits agree."""
    rng = np.random.default_rng(k)
    for samples in (k, k + 1, 40, 500):
        x = 100.0 + rng.normal(size=samples)
        y = 0.8 * x + 0.6 * rng.normal(size=samples)
        python = information.kozachenko_leonenko_mi(x, y, k)
        _assert_same(engine.py_kozachenko_leonenko_mi(x, y, k), python)
        _assert_same(engine.py_kozachenko_leonenko_mi(x, np.append(y, np.nan), k), python)


def test_neighbour_estimate_of_counts_that_repeat() -> None:
    """Counts depend on the noise: both estimates come near the information of their shares."""
    rng = np.random.default_rng(11)
    x = rng.integers(0, 3, 1500).astype(np.float64)
    y = np.where(rng.random(1500) < 0.8, x, rng.integers(0, 3, 1500)).astype(np.float64)
    pairs = np.histogram2d(x, y, bins=3)[0] / 1500
    chance = pairs.sum(axis=1, keepdims=True) * pairs.sum(axis=0, keepdims=True)
    nats = float(np.sum(pairs * np.log(pairs / chance)))
    # The estimates with eight sets of noise scatter by 0.02; the limit is five times that.
    for estimate in (engine.py_kozachenko_leonenko_mi, information.kozachenko_leonenko_mi):
        assert estimate(x, y) == pytest.approx(nats, abs=0.1)
    assert engine.py_kozachenko_leonenko_mi(x, y) == engine.py_kozachenko_leonenko_mi(x, y)


def test_the_defaults_are_those_of_python() -> None:
    """A call with the data alone gives the same value in both."""
    a, b = _coupled_trains(2000)
    for name in ("mutual_information", "transfer_entropy"):
        _assert_same(getattr(engine, f"py_{name}")(a, b), getattr(information, name)(a, b))
    for name in ("spike_train_entropy", "noise_entropy"):
        _assert_same(getattr(engine, f"py_{name}")(a), getattr(information, name)(a))
    x, y = np.random.default_rng(2).normal(size=(2, 50))
    python = information.kozachenko_leonenko_mi(x, y)
    _assert_same(engine.py_kozachenko_leonenko_mi(x, y), python)


@pytest.mark.parametrize("bin_size", [0, -5])
def test_bins_without_steps_are_refused(bin_size: int) -> None:
    """Python and engine refuse them with the same words."""
    a, b = _coupled_trains(100)
    message = f"bin_size must be a positive integer, got {bin_size}"
    for name in ("mutual_information", "transfer_entropy"):
        for paired in (getattr(engine, f"py_{name}"), getattr(information, name)):
            with pytest.raises(ValueError, match=message):
                paired(a, b, bin_size)
    for entropy in (engine.py_spike_train_entropy, information.spike_train_entropy):
        with pytest.raises(ValueError, match=message):
            entropy(a, bin_size)
    for entropy in (engine.py_noise_entropy, information.noise_entropy):
        with pytest.raises(ValueError, match=message):
            entropy(a, 2, bin_size)


def test_unusable_parameters_are_refused() -> None:
    """Words, repeats, neighbours and lags need a length or number that has a meaning."""
    a, b = _coupled_trains(100)
    for length in (0, 65, -1):
        for entropy in (engine.py_spike_train_entropy, information.spike_train_entropy):
            with pytest.raises(ValueError, match=f"between 1 and 64, got {length}"):
                entropy(a, 1, length)
    for entropy in (engine.py_noise_entropy, information.noise_entropy):
        with pytest.raises(ValueError, match="at least 2 and word_length at least 1, got 1, 4"):
            entropy(a, 1)
        with pytest.raises(ValueError, match="at least 2 and word_length at least 1, got 2, 0"):
            entropy(a, 2, 1, 0)
    x = np.arange(20.0)
    broken = np.where(x == 7.0, np.inf, x)
    for estimate in (engine.py_kozachenko_leonenko_mi, information.kozachenko_leonenko_mi):
        with pytest.raises(ValueError, match="k must be at least 1, got 0"):
            estimate(x, x, 0)
        with pytest.raises(ValueError, match="the samples must be finite"):
            estimate(x, broken)
    for transfer in (engine.py_transfer_entropy, information.transfer_entropy):
        for lag in (0, -2):
            with pytest.raises(ValueError, match=f"lag must be at least 1, got {lag}"):
                transfer(a, b, 1, lag)
    with pytest.raises(ValueError, match="train_b must be contiguous"):
        engine.py_mutual_information(a, b[::2])
