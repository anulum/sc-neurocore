# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of a filter whose model has no finite answer

"""Ask every backend of the Kalman filter for models that have no finite answer."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.world_model.predictive_model import KalmanFilter, LinearGaussianSSM
from tests.test_world_model.kalman_filter_hosts import require_kernel

BACKENDS = ("python", "rust", "julia", "go", "mojo")


def _model(growth: float, observed: list[list[float]], spread: float) -> LinearGaussianSSM:
    """Return a model of two states without a control input.

    Parameters
    ----------
    growth : float
        Factor of both states from one step to the next.
    observed : list[list[float]]
        The observation matrix.
    spread : float
        Variance of both states before the first observation.

    Returns
    -------
    LinearGaussianSSM
        The model.
    """
    return LinearGaussianSSM(
        A=growth * np.eye(2),
        B=np.zeros((2, 0)),
        C=np.array(observed),
        D=np.zeros((2, 0)),
        Q=0.1 * np.eye(2),
        R=0.2 * np.eye(2),
        mu_0=np.zeros(2),
        Sigma_0=spread * np.eye(2),
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_singular_innovation_covariance_is_the_same_error_everywhere(backend: str) -> None:
    """Two sensors of one state, whose noise is lost beside a variance of 2**80, are one sensor."""
    require_kernel(backend)
    model = _model(1.0, [[1.0, 0.0], [1.0, 0.0]], 2.0**80)
    with pytest.raises(np.linalg.LinAlgError) as refused:
        KalmanFilter(model).filter(np.ones((3, 2)), backend=backend)
    assert str(refused.value) == "innovation covariance must be positive definite"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.filterwarnings("ignore:(overflow|invalid value) encountered:RuntimeWarning")
def test_moments_beyond_float64_are_the_same_error_everywhere(backend: str) -> None:
    """A state that grows by 1e200 in a step has no variance that float64 can hold."""
    require_kernel(backend)
    model = _model(1e200, [[1.0, 0.0], [0.0, 1.0]], 1.0)
    with pytest.raises((ValueError, np.linalg.LinAlgError)) as refused:
        KalmanFilter(model).filter(np.ones((3, 2)), backend=backend)
    with pytest.raises(type(refused.value)) as reference:
        KalmanFilter(model).filter(np.ones((3, 2)), backend="python")
    assert str(refused.value) == str(reference.value)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.filterwarnings("ignore:(overflow|invalid value) encountered:RuntimeWarning")
def test_controls_that_leave_float64_are_the_same_error_everywhere(backend: str) -> None:
    """The controls alone drive the state out of range, so the reason is found only with them."""
    require_kernel(backend)
    model = LinearGaussianSSM(
        A=0.5 * np.eye(2),
        B=np.array([[1e200], [0.0]]),
        C=np.eye(2),
        D=np.zeros((2, 1)),
        Q=0.1 * np.eye(2),
        R=0.2 * np.eye(2),
        mu_0=np.zeros(2),
        Sigma_0=np.eye(2),
    )
    rest = KalmanFilter(model).filter(np.ones((3, 2)), np.zeros((3, 1)), backend=backend)
    assert np.isfinite(rest.means).all()
    with pytest.raises(ValueError) as refused:
        KalmanFilter(model).filter(np.ones((3, 2)), np.full((3, 1), 1e200), backend=backend)
    with pytest.raises(ValueError) as reference:
        KalmanFilter(model).filter(np.ones((3, 2)), np.full((3, 1), 1e200), backend="python")
    assert str(refused.value) == str(reference.value)
    assert "finite" in str(refused.value)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_same_sensors_have_an_answer_when_their_noise_counts(backend: str) -> None:
    """With a variance of one the two sensors differ, and each backend gives the numbers of Python."""
    require_kernel(backend)
    model = _model(1.0, [[1.0, 0.0], [1.0, 0.0]], 1.0)
    observations = np.array([[1.0, 0.5], [0.0, 0.25], [2.0, 1.5]])
    result = KalmanFilter(model).filter(observations, backend=backend)
    reference = KalmanFilter(model).filter(observations, backend="python")
    np.testing.assert_allclose(result.means, reference.means, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.covariances, reference.covariances, rtol=0, atol=1e-12)
