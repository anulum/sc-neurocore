# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the Kalman filter in sc_neurocore.control

"""Tests of the Kalman filter: its estimate, its covariance and what it refuses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.control import SpikingKalmanFilter


def test_a_step_gives_one_estimate_for_each_state() -> None:
    """Measure one of two states: the estimate has both, and the caller gets a copy of it."""
    kf = SpikingKalmanFilter(n_states=2, n_measurements=1)
    estimate = kf.step(np.array([1.0]))
    assert estimate.shape == (2,)
    estimate[:] = 9.0
    assert np.all(kf.x != 9.0)


def test_a_reset_returns_to_the_first_estimate() -> None:
    """After a reset the filter answers the same measurement as a new one does."""
    kf = SpikingKalmanFilter(2, 2)
    first = kf.step(np.ones(2))
    assert np.all(kf.step(np.ones(2)) != first)
    kf.reset()
    np.testing.assert_array_equal(kf.x, np.zeros(2))
    np.testing.assert_array_equal(kf.step(np.ones(2)), first)


def test_the_estimate_weighs_all_measurements_as_least_squares_does() -> None:
    """For a state that does not move, the filter ends at the weighted least-squares solution."""
    rng = np.random.default_rng(7)
    H = rng.normal(size=(3, 4))
    root = rng.normal(size=(3, 3))
    R = root @ root.T + 0.1 * np.eye(3)
    measured = rng.normal(size=(6, 3))
    kf = SpikingKalmanFilter(4, 3, H=H, Q=np.zeros((4, 4)), R=R)
    for z in measured:
        kf.step(z)
    weight = np.linalg.inv(R)
    information = np.eye(4) + len(measured) * H.T @ weight @ H
    np.testing.assert_allclose(
        kf.x, np.linalg.solve(information, H.T @ weight @ measured.sum(axis=0)), rtol=1e-9
    )
    np.testing.assert_allclose(kf.P, np.linalg.inv(information), rtol=1e-9)


@pytest.mark.parametrize(
    ("H", "R"),
    [
        pytest.param(np.eye(1), np.array([[-5.0]]), id="negative-noise"),
        pytest.param(np.ones((2, 1)), np.zeros((2, 2)), id="two-equal-measurements-without-noise"),
    ],
)
def test_a_measurement_without_a_valid_covariance_is_refused(
    H: np.ndarray[Any, Any], R: np.ndarray[Any, Any]
) -> None:
    """Refuse the update and keep the estimate and its covariance as they were."""
    kf = SpikingKalmanFilter(1, len(H), H=H, R=R)
    estimate, covariance = kf.predict(), kf.P.copy()
    with pytest.raises(np.linalg.LinAlgError, match="has to be positive definite"):
        kf.update(np.ones(len(H)))
    np.testing.assert_array_equal(kf.x, estimate)
    np.testing.assert_array_equal(kf.P, covariance)
