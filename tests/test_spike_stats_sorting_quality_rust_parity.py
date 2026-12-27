# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the Rust sorting-quality backend

"""The sorting-quality measures of the Rust engine against the Python code."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import sorting_quality
from sc_neurocore.analysis.spike_stats.sorting_quality import isolation_distance, l_ratio
from tests.engine_requirement import require_engine
from tests.sorting_quality_backend_support import (
    FEATURES,
    assert_backend_agrees,
    assert_backend_needs_data,
)

engine = require_engine()


def _clusters(
    n_a: int, n_b: int, n_features: int, apart: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Draw two normal clusters whose centres differ by ``apart`` in each feature."""
    rng = np.random.default_rng([n_a, n_b, n_features])
    return rng.normal(size=(n_a, n_features)), apart + rng.normal(size=(n_b, n_features))


def _assert_same(got: float, python: float) -> None:
    """Compare two results to the last digits; NaN and infinity must be so in both."""
    assert got == pytest.approx(python, rel=1e-10, abs=1e-12, nan_ok=True)


@pytest.mark.parametrize("n_features", FEATURES)
def test_the_backend_agrees_with_python(n_features: int) -> None:
    """Both metrics have the values of the Python code from one feature to many."""
    assert_backend_agrees("rust", n_features)


def test_a_cluster_needs_two_spikes() -> None:
    """One spike has no spread, so there is no distance."""
    assert_backend_agrees("rust", 2)
    assert_backend_needs_data("rust")


def test_auto_takes_the_engine() -> None:
    """The automatic choice gives exactly the values of the engine."""
    assert_backend_agrees("rust", 3)
    cluster, noise = np.random.default_rng(5).normal(size=(2, 30, 3))
    for metric in (isolation_distance, l_ratio):
        assert metric(cluster, noise) == metric(cluster, noise, backend="rust")


def test_unusable_features_are_refused_by_both() -> None:
    """Features that are not finite and a covariance without an inverse end in a ValueError."""
    cluster, noise = _clusters(20, 30, 2, 3.0)
    far = 2.0**50
    line = np.array([[-far, -far], [0.0, 0.0], [far, far]])
    for backend in ("rust", "python"):
        for metric in (isolation_distance, l_ratio):
            for broken in (np.nan, np.inf):
                with pytest.raises(ValueError):
                    metric(cluster, np.where(noise > 4.0, broken, noise), backend=backend)
            with pytest.raises(ValueError, match="not positive definite"):
                metric(line, noise, backend=backend)
    for name in ("isolation_distance", "l_ratio", "d_prime", "nn_hit_rate"):
        with pytest.raises(ValueError, match="need the same features, got 2 and 1"):
            getattr(engine, f"py_{name}")(cluster, noise[:, :1])


@pytest.mark.parametrize("n_features", [1, 2, 5])
@pytest.mark.parametrize("apart", [0.0, 0.7, 20.0])
def test_measures_of_two_clusters_have_the_values_of_python(n_features: int, apart: float) -> None:
    """Silhouette, d' and hit rate agree for mixed and for separate clusters."""
    a, b = _clusters(40, 70, n_features, apart)
    _assert_same(engine.py_d_prime(a, b), sorting_quality.d_prime(a, b))
    for k in (1, 4, 39, 40):
        _assert_same(engine.py_nn_hit_rate(a, b, k), sorting_quality.nn_hit_rate(a, b, k))
    points = np.vstack([a, b])
    labels = np.repeat([3, -1], [40, 70])
    # Point 0 is a cluster of its own.
    for marked in (labels, np.where(np.arange(110) == 0, 8, labels), np.zeros(110, dtype=np.int64)):
        python = sorting_quality.silhouette_score(points, marked)
        _assert_same(engine.py_silhouette_score(points, marked), python)


def test_clusters_without_spread_or_distance() -> None:
    """Points at one place have an infinite d' to another place and none to themselves or nothing."""
    here, there = np.ones((5, 2)), np.full((4, 2), 2.0)
    for d_prime in (engine.py_d_prime, sorting_quality.d_prime):
        assert d_prime(here, there) == np.inf
        assert d_prime(here, here) == 0.0
        assert np.isnan(d_prime(here, there[:0]))


@pytest.mark.parametrize("dt", [0.001, 0.0001, 0.0005])
@pytest.mark.parametrize("rate", [0.0, 0.02, 0.3, 1.0])
def test_measures_of_a_train_have_the_values_of_python(rate: float, dt: float) -> None:
    """Violations at whole and broken numbers of steps and the presence in all parts agree."""
    for steps in (0, 1, 37, 2003):
        train = (np.random.default_rng(steps).random(steps) < rate).astype(np.int32)
        for refractory_ms in (0.3, 1.0, 1.5, 2.2):
            python = sorting_quality.isi_violation_rate(train, dt, refractory_ms)
            _assert_same(engine.py_isi_violation_rate(train, dt, refractory_ms), python)
        for n_bins in (1, 7, 100, 5000):
            python = sorting_quality.presence_ratio(train, n_bins)
            _assert_same(engine.py_presence_ratio(train, n_bins), python)


@pytest.mark.parametrize("bins", [1, 5, 12, 100, 500])
@pytest.mark.parametrize("missing", [0.0, 0.1, 0.3, 0.6])
def test_amplitude_cutoff_has_the_values_of_python(missing: float, bins: int) -> None:
    """Few and many amplitudes, cut off below or not, agree in histograms of all sizes."""
    for spikes in (9, 10, 300, 5000):
        drawn = np.sort(np.random.default_rng(spikes).normal(50.0, 7.0, spikes))
        amplitudes = drawn[int(missing * spikes) :]
        python = sorting_quality.amplitude_cutoff(amplitudes, bins)
        _assert_same(engine.py_amplitude_cutoff(amplitudes, bins), python)
        equal = np.full(spikes, 0.1)
        python = sorting_quality.amplitude_cutoff(equal, bins)
        _assert_same(engine.py_amplitude_cutoff(equal, bins), python)


def test_waveform_measures_have_the_values_of_python() -> None:
    """Signal-to-noise ratio and drift agree, also for a matrix stored by columns."""
    rng = np.random.default_rng(8)
    waveforms = rng.normal(size=(203, 30)) + 5.0 * np.sin(np.arange(30) / 5.0)
    times = rng.permutation(203).astype(np.float64)
    for stored in (waveforms, np.asfortranarray(waveforms), waveforms[::2], waveforms[:1]):
        _assert_same(engine.py_snr(stored), sorting_quality.snr(stored))
        moments = times[: stored.shape[0]]
        for n_bins in (1, 10, 100, 203):
            python = sorting_quality.drift_metric(stored, moments, n_bins)
            _assert_same(engine.py_drift_metric(stored, moments, n_bins), python)
    for equal in (np.zeros((6, 4)), np.tile([0.0, -1.0, 0.5], (6, 1))):
        _assert_same(engine.py_snr(equal), sorting_quality.snr(equal))
        python = sorting_quality.drift_metric(equal, times[:6], 3)
        _assert_same(engine.py_drift_metric(equal, times[:6], 3), python)


def test_the_defaults_are_those_of_python() -> None:
    """A call with the data alone gives the same value in both."""
    a, b = _clusters(40, 70, 3, 0.5)
    _assert_same(engine.py_nn_hit_rate(a, b), sorting_quality.nn_hit_rate(a, b))
    train = (a.ravel() > 0.5).astype(np.int32)
    for name in ("isi_violation_rate", "presence_ratio"):
        _assert_same(getattr(engine, f"py_{name}")(train), getattr(sorting_quality, name)(train))
    amplitudes = b.ravel()
    python = sorting_quality.amplitude_cutoff(amplitudes)
    _assert_same(engine.py_amplitude_cutoff(amplitudes), python)
    times = np.arange(70.0)
    _assert_same(engine.py_drift_metric(b, times), sorting_quality.drift_metric(b, times))


def test_unusable_parameters_are_refused() -> None:
    """Python and engine refuse the same parameters with the same words."""
    a, b = _clusters(20, 30, 2, 3.0)
    train = np.ones(30, dtype=np.int32)
    for hit_rate in (engine.py_nn_hit_rate, sorting_quality.nn_hit_rate):
        with pytest.raises(ValueError, match="k must be at least 1, got 0"):
            hit_rate(a, b, 0)
    for violations in (engine.py_isi_violation_rate, sorting_quality.isi_violation_rate):
        for dt in (0.0, -0.5, np.nan):
            with pytest.raises(ValueError, match="dt must be above zero, got"):
                violations(train, dt)
    for presence in (engine.py_presence_ratio, sorting_quality.presence_ratio):
        with pytest.raises(ValueError, match="n_bins must be at least 1, got -1"):
            presence(train, -1)
    for drift in (engine.py_drift_metric, sorting_quality.drift_metric):
        with pytest.raises(ValueError, match="20 waveforms need as many timestamps, got 30"):
            drift(a, np.arange(30.0))
        with pytest.raises(ValueError, match="must be"):
            drift(a, np.arange(20.0), 0)
    for cutoff in (engine.py_amplitude_cutoff, sorting_quality.amplitude_cutoff):
        with pytest.raises(ValueError, match="bins"):
            cutoff(a.ravel(), 0)
        with pytest.raises(ValueError, match="finite"):
            cutoff(np.append(a.ravel(), np.inf), 10)
    with pytest.raises(ValueError, match="20 points need as many labels, got 30"):
        engine.py_silhouette_score(a, np.zeros(30, dtype=np.int64))
