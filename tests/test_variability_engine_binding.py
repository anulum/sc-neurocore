# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's measures of variability against the Python functions

"""Interval measures, entropies and the fluctuation analysis of the engine against Python."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore import spike_train_statistics
from sc_neurocore.analysis.spike_stats import variability
from tests.engine_requirement import require_engine

engine = require_engine()

#: Trains without spikes, with one, with two and with a spike in each step.
SCARCE: tuple[list[int], ...] = ([], [0], [0, 0, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1, 1, 1])


def _train(steps: int, rate: float = 0.2) -> np.ndarray[Any, Any]:
    """Draw a train with a spike in a share of ``rate`` of the steps."""
    return (np.random.default_rng(steps).random(steps) < rate).astype(np.int32)


def _assert_same(got: float, python: float) -> None:
    """Compare two results to the last digits; NaN and infinity must be so in both."""
    assert got == pytest.approx(python, rel=1e-10, abs=1e-12, nan_ok=True)


@pytest.mark.parametrize("dt", [0.001, 0.0001, 0.0])
@pytest.mark.parametrize("train", [*SCARCE, _train(50), _train(3000), _train(900, 0.9)])
def test_interval_measures_have_the_values_of_python(
    train: list[int] | np.ndarray[Any, Any], dt: float
) -> None:
    """CV, CV2 and LV agree for trains with and without intervals."""
    spikes = np.array(train, dtype=np.int32)
    _assert_same(engine.py_cv_isi(spikes, dt), variability.cv_isi(spikes, dt))
    _assert_same(engine.py_cv2(spikes, dt), variability.cv2(spikes, dt))
    _assert_same(engine.py_local_variation(spikes, dt), variability.local_variation(spikes, dt))


@pytest.mark.parametrize("dt", [0.001, 0.0001, 0.0003])
@pytest.mark.parametrize("window_ms", [0.05, 0.3, 2.5, 7.0, 50.0, 1e9])
def test_fano_factor_has_the_values_of_python(window_ms: float, dt: float) -> None:
    """Windows of whole steps, of a broken number of steps and longer than the train agree."""
    for train in (_train(3001), np.zeros(200, dtype=np.int32), np.array([], dtype=np.int32)):
        python = variability.fano_factor(train, window_ms, dt)
        _assert_same(engine.py_fano_factor(train, window_ms, dt), python)


@pytest.mark.parametrize("train", [*SCARCE, _train(400, 0.5), _train(400, 0.05)])
def test_entropies_have_the_values_of_python(train: list[int] | np.ndarray[Any, Any]) -> None:
    """Complexity, approximate and sample entropy agree for all lengths of the stretches."""
    spikes = np.array(train, dtype=np.int32)
    complexity = variability.lempel_ziv_complexity(spikes)
    _assert_same(engine.py_lempel_ziv_complexity(spikes), complexity)
    for m in (1, 2, 5):
        for r_factor in (0.2, 0.0, 3.0):
            _assert_same(
                engine.py_approximate_entropy(spikes, m, r_factor),
                variability.approximate_entropy(spikes, m, r_factor),
            )
            _assert_same(
                engine.py_sample_entropy(spikes, m, r_factor),
                variability.sample_entropy(spikes, m, r_factor),
            )


@pytest.mark.parametrize("order", [1, 2, 3, 5])
@pytest.mark.parametrize("delay", [1, 2, 7])
def test_permutation_entropy_has_the_values_of_the_shipped_core(order: int, delay: int) -> None:
    """Trains of just enough steps, one step less and many more agree."""
    for steps in (0, order * delay - 1, order * delay, 1000):
        train = _train(steps, 0.4)
        python = spike_train_statistics.permutation_entropy(train, order, delay)
        _assert_same(engine.py_permutation_entropy(train, order, delay), python)


@pytest.mark.parametrize("min_window", [3, 10, 40])
def test_fluctuation_analysis_has_the_values_of_python(min_window: int) -> None:
    """The exponents agree from too short trains to long ones, and for one without spikes."""
    for steps in (0, 4 * min_window - 1, 4 * min_window, 40 * min_window, 5000):
        for train in (_train(steps), np.zeros(steps, dtype=np.int32)):
            python = variability.hurst_exponent(train, min_window)
            got = engine.py_hurst_exponent(train, min_window)
            assert got == pytest.approx(python, rel=1e-9, abs=1e-9, nan_ok=True)


def test_a_random_train_has_the_complexity_of_its_limit() -> None:
    """With a spike in half of 4000 steps the words come near the limit, and few in a regular one."""
    assert engine.py_lempel_ziv_complexity(_train(4000, 0.5)) == pytest.approx(1.0, abs=0.1)
    assert engine.py_lempel_ziv_complexity(np.tile([1, 0, 0, 0], 1000).astype(np.int32)) < 0.02


def test_the_defaults_are_those_of_python() -> None:
    """A call with a train alone gives the same value in both."""
    train = _train(700)
    for name in ("cv_isi", "cv2", "local_variation", "fano_factor", "permutation_entropy"):
        _assert_same(getattr(engine, f"py_{name}")(train), getattr(variability, name)(train))
    for name in ("approximate_entropy", "sample_entropy", "hurst_exponent"):
        python = getattr(variability, name)(train)
        assert getattr(engine, f"py_{name}")(train) == pytest.approx(python, rel=1e-7)


@pytest.mark.parametrize("dt", [-0.001, np.inf, np.nan])
def test_a_time_step_without_a_meaning_is_refused(dt: float) -> None:
    """Python and engine refuse it with the same words."""
    train = _train(50)
    for name in ("cv_isi", "cv2", "local_variation"):
        for measure in (getattr(engine, f"py_{name}"), getattr(variability, name)):
            with pytest.raises(ValueError, match="dt must be a finite non-negative real number"):
                measure(train, dt)
    for measure in (engine.py_fano_factor, variability.fano_factor):
        with pytest.raises(ValueError, match="dt must be a finite positive real number"):
            measure(train, 50.0, dt)
        with pytest.raises(ValueError, match="window_ms must be a finite positive real number"):
            measure(train, dt)


def test_unusable_parameters_are_refused() -> None:
    """Negative lengths, tolerances and orders end in the error of the Python function."""
    train = _train(50)
    for sampled in (engine.py_sample_entropy, variability.sample_entropy):
        with pytest.raises(ValueError, match="must not be negative, got -1, 0.2"):
            sampled(train, -1)
        with pytest.raises(ValueError, match="must not be negative, got 2, -1.0"):
            sampled(train, 2, -1.0)
    for permuted in (engine.py_permutation_entropy, spike_train_statistics.permutation_entropy):
        with pytest.raises(ValueError, match="at least 1, got order=0, delay=1"):
            permuted(train, 0)
        with pytest.raises(ValueError, match="at least 1, got order=3, delay=-2"):
            permuted(train, 3, -2)
    for exponent in (engine.py_hurst_exponent, variability.hurst_exponent):
        for min_window in (2, 0, -4):
            with pytest.raises(ValueError, match=f"must be at least 3, got {min_window}"):
                exponent(train, min_window)
    with pytest.raises(ValueError, match="binary_train must be contiguous"):
        engine.py_cv_isi(train[::2])
