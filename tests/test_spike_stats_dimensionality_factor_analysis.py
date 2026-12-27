# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the factor analysis of spike counts

"""Factor analysis against one step by hand, the normal likelihood and a known model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from sc_neurocore.analysis.spike_stats.dimensionality import factor_analysis


def _counts(
    loadings: np.ndarray[Any, Any], noise: float, n_bins: int
) -> list[np.ndarray[Any, Any]]:
    """Draw values with the covariance ``L L' + noise I`` in the sample itself.

    Parameters
    ----------
    loadings : np.ndarray[Any, Any]
        Loadings ``L``, shape ``(n_neurons, n_factors)``.
    noise : float
        Variance of the noise of every neuron.
    n_bins : int
        Number of samples per neuron.

    Returns
    -------
    list[np.ndarray[Any, Any]]
        One row of samples per neuron.
    """
    n_neurons = loadings.shape[0]
    raw = np.random.default_rng(4).normal(size=(n_neurons, n_bins))
    raw -= raw.mean(axis=1, keepdims=True)
    white = np.linalg.solve(np.linalg.cholesky(raw @ raw.T / n_bins), raw)
    covariance = loadings @ loadings.T + noise * np.eye(n_neurons)
    return list(np.linalg.cholesky(covariance) @ white)


def test_one_step_by_hand() -> None:
    """The covariance diag(4, 1) turns the loadings diag(2, 1) into diag(4/3, 2/3)."""
    # L = diag(2, 1) and Psi = (4, 1): M = 2 I, E[zz'] = 1/2 + 1/4, new L = (L / 2) / (3 / 4).
    trains = [np.array([4, 4, 0, 0]), np.array([2, 0, 2, 0])]
    loadings, psi = factor_analysis(trains, n_factors=2, bin_size=1, n_iter=1)
    np.testing.assert_allclose(loadings, np.diag([4 / 3, 2 / 3]), atol=1e-9)
    np.testing.assert_allclose(psi, [4 - 4 / 3, 1 - 1 / 3], rtol=1e-9)


@pytest.mark.parametrize("n_factors", [1, 2, 3])
def test_every_iteration_raises_the_likelihood(n_factors: int) -> None:
    """The normal log-likelihood of the samples never falls from one iteration to the next."""
    rng = np.random.default_rng(12)
    trains = list(rng.poisson(rng.gamma(4.0, 1.0, size=60) * np.arange(1, 6)[:, None]))
    centred = np.array(trains) - np.mean(trains, axis=1, keepdims=True)
    values = []
    for n_iter in range(12):
        loadings, psi = factor_analysis(trains, n_factors, 1, n_iter)
        model = multivariate_normal(cov=loadings @ loadings.T + np.diag(psi))
        values.append(float(np.sum(model.logpdf(centred.T))))
    assert np.all(np.diff(values) > 0.0)


@pytest.mark.parametrize("n_factors", [1, 2, 3])
def test_a_shared_variance_and_its_noise_are_recovered(n_factors: int) -> None:
    """Six neurons that share the variance 1 over noise of 0.5 keep both with spare factors."""
    trains = _counts(np.ones((6, 1)), 0.5, 200)
    loadings, psi = factor_analysis(trains, n_factors, 1, 3000)
    shared = loadings @ loadings.T
    # The likelihood is largest where the model has the covariance of the sample.
    np.testing.assert_allclose(shared + np.diag(psi), np.ones((6, 6)) + 0.5 * np.eye(6), atol=1e-3)
    if n_factors == 1:
        np.testing.assert_allclose(np.abs(loadings), 1.0, atol=1e-3)
        np.testing.assert_allclose(psi, 0.5, atol=1e-3)


def test_two_factors_give_back_their_covariance() -> None:
    """Two groups of four neurons, each with a source of its own, keep L L' and the noise."""
    truth = np.zeros((8, 2))
    truth[:4, 0], truth[4:, 1] = [1.0, 0.8, 1.2, 0.9], [0.7, 1.1, 1.0, 1.3]
    loadings, psi = factor_analysis(_counts(truth, 0.4, 300), 2, 1, 2000)
    np.testing.assert_allclose(loadings @ loadings.T, truth @ truth.T, atol=1e-3)
    np.testing.assert_allclose(psi, 0.4, atol=1e-3)


def test_shapes_and_the_number_of_factors() -> None:
    """More factors than neurons are cut to the neurons, and no trains give empty arrays."""
    rng = np.random.default_rng(2)
    trains = [rng.integers(0, 2, size=100) for _ in range(3)]
    loadings, psi = factor_analysis(trains, n_factors=5)
    assert loadings.shape == (3, 3) and psi.shape == (3,)
    assert np.all(psi >= 1e-6)
    loadings, psi = factor_analysis([])
    assert loadings.size == 0 and psi.size == 0


def test_unknown_backends_are_refused() -> None:
    """A name that is not in the list of backends is an error, also without trains."""
    with pytest.raises(ValueError, match="'cuda' is not available"):
        factor_analysis([], backend="cuda")
