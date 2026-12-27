# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Units and M step of the Gaussian process factor analysis

"""GPFA against the dense Gaussian model: timescales in ms and a joint fit of ``C`` and ``d``.

The dense model is ``y(t) = C x(t) + d + noise``. The bins of each latent have the correlation
``exp(-t**2 / (2 tau**2))`` over a time ``t``, and the code adds ``1e-6`` to every variance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from sc_neurocore.analysis.spike_stats import gpfa, gpfa_transform
from sc_neurocore.analysis.spike_stats.gpfa import gpfa_em, gpfa_pca_init

Array = np.ndarray[Any, Any]


def _trains(n_neurons: int = 5, steps: int = 600, seed: int = 0) -> list[Array]:
    """Return spike trains whose rates rise and fall together, some of them in opposition."""
    rng = np.random.default_rng(seed)
    drive = np.sin(np.arange(steps) / 40.0) + np.arange(steps) / steps
    weights = np.linspace(-0.12, 0.2, n_neurons)
    return [(rng.random(steps) < 0.25 + w * drive).astype(np.int32) for w in weights]


def _counts(trains: list[Array], steps: int) -> Array:
    """Count spikes in bins of a number of steps."""
    size = trains[0].size // steps * steps
    return np.array([train[:size].reshape(-1, steps).sum(axis=1) for train in trains], dtype=float)


def _posterior(y: Array, c: Array, d: Array, r: Array, width: Array) -> tuple[Array, Array]:
    """Condition all latents on all counts; ``width`` is the bin width divided by each ``tau``."""
    n_latents, n_bins = c.shape[1], y.shape[1]
    apart = np.subtract.outer(np.arange(n_bins), np.arange(n_bins))
    prior = np.zeros((n_latents * n_bins,) * 2)
    for j in range(n_latents):
        rows = slice(j * n_bins, (j + 1) * n_bins)
        prior[rows, rows] = np.exp(-((apart * width[j]) ** 2) / 2) + 1e-6 * np.eye(n_bins)
    loads = np.kron(c, np.eye(n_bins))
    marginal = loads @ prior @ loads.T + np.kron(r, np.eye(n_bins))
    gain = np.linalg.solve(marginal, loads @ prior).T
    mean = gain @ (y - d[:, None]).ravel()
    return mean.reshape(n_latents, n_bins), prior - gain @ loads @ prior


def _log_likelihood(y: Array, c: Array, d: Array, r: Array, width: float) -> float:
    """Evaluate the density of all counts under the dense marginal covariance."""
    n_bins = y.shape[1]
    apart = np.subtract.outer(np.arange(n_bins), np.arange(n_bins))
    kernel = np.exp(-((apart * width) ** 2) / 2) + 1e-6 * np.eye(n_bins)
    covariance = np.kron(c @ c.T, kernel) + np.kron(r, np.eye(n_bins))
    return float(multivariate_normal(np.repeat(d, n_bins), covariance).logpdf(y.ravel()))


@pytest.mark.parametrize(("bin_ms", "steps"), [(20.0, 20), (10.0, 10), (2.5, 2)])
def test_the_timescale_is_two_bins_in_milliseconds(bin_ms: float, steps: int) -> None:
    """The first E step uses a timescale of ``2 * steps`` ms for bins of ``steps`` ms."""
    trains = [train[: 30 * steps] for train in _trains()]
    fitted = gpfa(trains, n_latents=2, bin_ms=bin_ms, max_iter=1, backend="python")
    np.testing.assert_allclose(fitted["tau"], 2.0 * steps, rtol=1e-12)
    y = _counts(trains, steps)
    c, d, r, tau = gpfa_pca_init(y, 2, float(steps))
    expected, _ = _posterior(y, c, d, r, steps / tau)
    np.testing.assert_allclose(fitted["trajectories"], expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("steps", [5, 20, 40])
def test_a_projection_keeps_the_time_of_the_fit(steps: int) -> None:
    """Bins of another width change the number of bins in a timescale, not its length."""
    trains = _trains(3)
    params = {
        "C": np.array([[1.0, 0.2], [0.5, -0.8], [-0.3, 0.6]]),
        "d": np.array([0.5, 1.0, 1.5]),
        "R": np.diag([0.4, 0.8, 1.2]),
        "tau": np.array([40.0, 100.0]),
    }
    y = _counts(trains, steps)
    expected, _ = _posterior(y, params["C"], params["d"], params["R"], steps / params["tau"])
    projected = gpfa_transform(trains, params, bin_ms=float(steps))
    np.testing.assert_allclose(projected, expected, rtol=1e-5, atol=1e-6)


def test_loadings_and_offsets_solve_one_regression() -> None:
    """After one iteration ``[C, d]`` solves the normal equations of the latents and a constant."""
    y = _counts(_trains(), 20)
    c0, d0, r0 = np.linspace(-1.0, 1.0, 10).reshape(5, 2), np.arange(5.0), np.diag(np.full(5, 0.7))
    tau = np.array([2.0, 3.0])
    latents, spread = _posterior(y, c0, d0, r0, 1.0 / tau)
    assert np.abs(latents.mean(axis=1)).min() > 0.1

    n_bins = y.shape[1]
    design = np.vstack([latents, np.ones(n_bins)])
    moments = design @ design.T
    for j in range(2):
        for k in range(2):
            block = spread[j * n_bins : (j + 1) * n_bins, k * n_bins : (k + 1) * n_bins]
            moments[j, k] += np.trace(block)
    joint = np.linalg.solve(moments, design @ y.T).T
    noise = np.mean(y * y, axis=1) - np.sum(joint * (y @ design.T), axis=1) / n_bins

    x, c, d, r, _ = gpfa_em(y, c0, d0, r0, tau, 1, 0.0)
    np.testing.assert_allclose(x, latents, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(c, joint[:, :2], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(d, joint[:, 2], rtol=1e-6)
    np.testing.assert_allclose(r, np.diag(noise), rtol=1e-6)


def test_every_iteration_raises_the_likelihood() -> None:
    """EM with a joint M step never lowers the likelihood, which equals the dense density."""
    y = _counts(_trains(seed=3), 20)
    c0, d0, r0, tau = gpfa_pca_init(y, 2, 20.0)
    start = d0 + 0.8
    previous = _log_likelihood(y, c0, start, r0, 0.5)
    for iterations in range(1, 9):
        _, c, d, r, values = gpfa_em(y, c0, start, r0, tau / 20.0, iterations, 0.0)
        assert len(values) == iterations
        assert values[-1] == pytest.approx(_log_likelihood(y, c, d, r, 0.5), rel=1e-7)
        assert values[-1] > previous
        previous = values[-1]


def test_the_offset_is_not_the_mean_of_the_counts() -> None:
    """Latents that do not average to zero carry a part of the mean counts."""
    y = _counts(_trains(), 20)
    c0, d0, r0, tau = gpfa_pca_init(y, 2, 20.0)
    x, c, d, _, _ = gpfa_em(y, c0, d0 + 0.8, r0, tau / 20.0, 5, 0.0)
    assert np.abs(d - y.mean(axis=1)).max() > 0.01
    np.testing.assert_allclose(c @ x.mean(axis=1) + d, y.mean(axis=1), rtol=1e-6)


def test_the_start_values_are_principal_components() -> None:
    """Two opposite neurons with the centred counts 1, 1, -1, -1 have one component of size 1."""
    y = np.array([[2.0, 2.0, 0.0, 0.0], [1.0, 1.0, 3.0, 3.0]])
    c, d, r, tau = gpfa_pca_init(y, 1, 5.0)
    np.testing.assert_allclose(np.abs(c), 1.0, rtol=1e-12)
    np.testing.assert_allclose(c.sum(), 0.0, atol=1e-12)
    np.testing.assert_allclose(d, [1.0, 2.0])
    np.testing.assert_allclose(r, 1.0001 * np.eye(2))
    np.testing.assert_allclose(tau, [10.0])
