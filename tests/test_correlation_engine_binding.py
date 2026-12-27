# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's correlations of spike trains against the Python functions

"""Correlation, synchrony and covariance of the compiled engine against the Python functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _trials(seed: int, *shape: int) -> np.ndarray[Any, Any]:
    """Draw trains whose rate changes from trial to trial and from step to step."""
    rng = np.random.default_rng(seed)
    rate = 0.05 + 0.3 * rng.random((shape[0], 1)) * rng.random(shape[1])
    trains: np.ndarray[Any, Any] = (rng.random(shape) < rate).astype(np.int32)
    return trains


def _train(spikes: list[int], steps: int = 100) -> np.ndarray[Any, Any]:
    """Return a train with spikes at the given steps."""
    train = np.zeros(steps, dtype=np.int32)
    train[spikes] = 1
    return train


def _same(name: str, *arguments: Any) -> None:
    """Compare a function of the engine with the Python one up to rounding, NaN with NaN."""
    got = getattr(engine, f"py_{name}")(*arguments)
    python = getattr(spike_stats, name)(*arguments)
    if not isinstance(python, tuple):
        got, python = (got,), (python,)
    for one, other in zip(got, python, strict=True):
        assert np.shape(one) == np.shape(other)
        np.testing.assert_allclose(one, other, rtol=1e-9, atol=1e-11)


# ── Two trains ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name", ["event_synchronization", "spike_time_tiling_coefficient", "coincidence_index"]
)
@pytest.mark.parametrize("reach_ms", [0.0, 0.3, 0.7, 2.5, 1000.0])
def test_pairs_of_spikes_have_the_values_of_python(name: str, reach_ms: float) -> None:
    """Dense, sparse and silent trains of different lengths agree at every reach."""
    a, b = _trials(1, 2, 900)
    trains = (a, b[:-7], _train([0, 98]), _train([]), _train([], 0))
    for dt in (0.0001, 0.001):
        for one in trains:
            for other in trains:
                _same(name, one, other, dt, reach_ms)


def test_a_pair_at_the_limit_counts() -> None:
    """Three steps of 0.1 ms are 0.3 ms, although the difference of two times can exceed them."""
    a, b = _train([10, 40]), _train([13, 43])
    assert engine.py_event_synchronization(a, b, 0.0001, 0.3) == 1.0
    assert engine.py_event_synchronization(a, b, 0.0001, 0.29) == 0.0


def test_tiling_coefficient_and_coincidence_index_by_hand() -> None:
    """A spike far from the only tile gives minus the share of the tile, here 4 of 100 steps.

    One pair in 100 steps, where a window of five steps has 0.05 pairs by chance, has the index 20.
    """
    a = _train([10])
    assert engine.py_spike_time_tiling_coefficient(a, _train([13]), 0.001, 2.0) == pytest.approx(
        -0.04
    )
    assert engine.py_spike_time_tiling_coefficient(a, _train([90]), 0.001, 100.0) == 1.0
    assert engine.py_coincidence_index(a, _train([12])) == pytest.approx(20.0)


def test_lags_are_whole_steps() -> None:
    """0.3 ms are three steps of 0.1 ms, and lags beyond the trains have the correlation 0."""
    a, b = _trials(11, 2, 40)
    for max_lag_ms, dt in ((0.0, 0.001), (0.3, 0.0001), (0.7, 0.0001), (60.0, 0.001), (2.5, 0.001)):
        _same("cross_correlation", a, b[:-3], max_lag_ms, dt)
    for constant in (_train([]), _train([], 0), np.ones(40, dtype=np.int32)):
        _same("cross_correlation", a, constant, 5.0, 0.001)


@pytest.mark.parametrize("max_lag_ms", [0.0, 0.1, 0.3, 0.4, 100.0])
def test_autocorrelation_time_has_the_values_of_python(max_lag_ms: float) -> None:
    """The longest lag itself counts, and a train that does not vary has no time."""
    regular = np.repeat(_trials(12, 1, 60)[0], 5)
    for train in (regular, regular[:7], _train([]), np.ones(40, dtype=np.int32)):
        _same("autocorrelation_time", train, 0.0001, max_lag_ms)


@pytest.mark.parametrize("steps", [8, 9, 100, 2049])
@pytest.mark.parametrize("segment", [None, 5])
def test_coherence_has_the_values_of_python(steps: int, segment: int | None) -> None:
    """Segments of the default and of a given length agree at every frequency."""
    a, b = _trials(9, 2, steps)
    _same("spike_train_coherence", a, b, 0.002, segment)


# ── Many trains ─────────────────────────────────────────────────────


@pytest.mark.parametrize("neurons", [1, 2, 7])
def test_populations_have_the_matrices_of_python(neurons: int) -> None:
    """Trains of different lengths agree in the correlation and in both covariances."""
    trains = [train[: 500 - k] for k, train in enumerate(_trials(3, neurons, 500))]
    _same("pairwise_correlation", trains)
    for bin_size in (1, 7, 50, 240):
        _same("covariance_matrix", trains, bin_size)
        _same("spike_count_covariance", trains, bin_size)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_train_that_does_not_vary_has_no_correlation() -> None:
    """Its row and column are NaN, and without trains the matrix has the shape (1, 0)."""
    a = _trials(4, 1, 100)[0]
    _same("pairwise_correlation", [a, _train([])])
    _same("pairwise_correlation", [a, _train([], 0)])
    assert np.isnan(engine.py_pairwise_correlation([a, _train([])])[1]).all()
    _same("pairwise_correlation", [])


@pytest.mark.parametrize("bin_size", [1, 7, 50, 1000])
def test_trials_have_the_correlations_of_python(bin_size: int) -> None:
    """Neurons with recordings of different lengths agree in noise, signal and joint PSTH."""
    neurons = [_trials(seed, 6, steps) for seed, steps in ((1, 400), (2, 430), (3, 399))]
    _same("noise_correlation", neurons, bin_size)
    _same("signal_correlation", neurons, bin_size)
    _same("joint_psth", neurons[0], neurons[1], bin_size)


def test_trials_need_no_memory_order() -> None:
    """Views of a larger array have the correlations of their copies."""
    whole = [_trials(seed, 8, 600).T for seed in (4, 5)]
    views = [train[::2].T for train in whole]
    assert not views[0].flags.c_contiguous
    copies = [np.ascontiguousarray(view) for view in views]
    for measure in (engine.py_noise_correlation, engine.py_signal_correlation):
        np.testing.assert_array_equal(measure(views, 20), measure(copies, 20))
    np.testing.assert_array_equal(engine.py_joint_psth(*views), engine.py_joint_psth(*copies))


def test_single_trains_have_a_signal_correlation() -> None:
    """One train per neuron is one trial."""
    _same("signal_correlation", [_trials(6, 1, 500)[0], _trials(7, 1, 500)[0]], 20)


def test_trials_by_hand() -> None:
    """Residuals [1, -1], [-1, 1] and [0, -1/2], [0, 1/2] have the correlation 1 / sqrt(2)."""
    first = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int32)
    second = np.array([[1, 0, 0, 0], [0, 1, 1, 0]], dtype=np.int32)
    noise = engine.py_noise_correlation([first, second], bin_size=2)
    np.testing.assert_allclose(noise, [[1.0, np.sqrt(0.5)], [np.sqrt(0.5), 1.0]], rtol=1e-12)
    joint = engine.py_joint_psth(first, second, bin_size=2)
    np.testing.assert_allclose(joint, [[0.0, -0.5], [0.0, 0.5]], atol=1e-12)


# ── Input without a meaning ─────────────────────────────────────────


def test_input_that_python_refuses_is_refused_with_its_message() -> None:
    """Lags, steps, segments, bins and trials without a meaning raise the same error."""
    a, b = _trials(13, 2, 40)
    neuron = _trials(8, 4, 100)
    calls: list[tuple[str, tuple[Any, ...]]] = [
        ("cross_correlation", (a, b, -1.0, 0.001)),
        ("cross_correlation", (a, b, 1.0, 0.0)),
        ("event_synchronization", (a, b, 0.0, 5.0)),
        ("event_synchronization", (a, b, 0.001, -5.0)),
        ("spike_time_tiling_coefficient", (a, b, 0.001, -5.0)),
        ("coincidence_index", (a, b, 0.001, -2.0)),
        ("autocorrelation_time", (a, 0.001, -1.0)),
        ("spike_train_coherence", (a, b, 0.001, 1)),
        ("spike_train_coherence", (a, b, 0.001, 27)),
        ("covariance_matrix", ([], 10)),
        ("covariance_matrix", ([a, b], 21)),
        ("covariance_matrix", ([a, b], 0)),
        ("spike_count_covariance", ([a, b[:9]], 5)),
        ("noise_correlation", ([a, b], 10)),
        ("noise_correlation", ([neuron, neuron[:3]], 10)),
        ("noise_correlation", ([neuron, neuron], 0)),
        ("signal_correlation", ([neuron, neuron[0]], 10)),
        ("signal_correlation", ([], 10)),
        ("joint_psth", (a, b, 10)),
        ("joint_psth", (neuron, neuron[:2], 10)),
        ("joint_psth", (neuron, neuron, 0)),
    ]
    for name, arguments in calls:
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(*arguments)
        with pytest.raises(ValueError) as got:
            getattr(engine, f"py_{name}")(*arguments)
        assert str(got.value) == str(python.value)


def test_arrays_with_gaps_and_a_step_without_a_length_are_refused() -> None:
    """The engine reads contiguous trains only, and a frequency needs a time step."""
    a, b = _trials(14, 2, 40)
    for name in (
        "cross_correlation",
        "event_synchronization",
        "spike_time_tiling_coefficient",
        "coincidence_index",
        "spike_train_coherence",
    ):
        with pytest.raises(ValueError, match="train_b must be contiguous"):
            getattr(engine, f"py_{name}")(a, b[::2])
    with pytest.raises(ValueError, match="binary_train must be contiguous"):
        engine.py_autocorrelation_time(a[::2])
    with pytest.raises(ValueError, match="trains must be contiguous"):
        engine.py_pairwise_correlation([a, b[::2]])
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        engine.py_spike_train_coherence(a, b, dt=0.0)
