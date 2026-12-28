# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the linear-quadratic regulator

"""Tests of the linear-quadratic regulator: its gain, its effect and what it refuses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.control import SpikingLQR

ONE = np.eye(1)


def _mass(dt: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return a rotating mass (angle, speed) that a torque turns, sampled every ``dt`` seconds."""
    return np.array([[1.0, dt], [0.0, 1.0]]), np.array([[0.0], [dt]])


def _cost(
    A: np.ndarray[Any, Any], B: np.ndarray[Any, Any], K: np.ndarray[Any, Any], steps: int
) -> float:
    """Return the summed cost of state and input from (1, 0) under the gain ``K``."""
    x, cost = np.array([1.0, 0.0]), 0.0
    for _ in range(steps):
        u = -K @ x
        cost += float(x @ x + u @ u)
        x = A @ x + B @ u
    return cost


def test_the_gain_maps_the_state_to_the_inputs() -> None:
    """The gain has one row for each input, and the caller gets a copy of it."""
    A, B = _mass(0.1)
    lqr = SpikingLQR(A, B)
    gain = lqr.gain_matrix
    assert gain.shape == (1, 2)
    state = np.array([1.0, 0.5])
    np.testing.assert_array_equal(lqr.control(state), -gain @ state)
    gain[:] = 0.0
    assert np.all(lqr.gain_matrix != 0.0)


@pytest.mark.parametrize(
    ("a", "b", "q", "r"),
    [
        pytest.param(0.5, 1.0, 1.0, 1.0, id="stable"),
        pytest.param(1.0, 0.001, 1.0, 1.0, id="weak-input"),
        pytest.param(1.05, 0.001, 1e-6, 1.0, id="unstable-and-weak-input"),
        pytest.param(2.0, 1.0, 0.0, 1.0, id="unstable-without-a-state-cost"),
    ],
)
def test_the_gain_of_one_state_is_the_root_of_its_quadratic_equation(
    a: float, b: float, q: float, r: float
) -> None:
    """For one state the Riccati equation is quadratic; its larger root gives the gain."""
    half = (r - a * a * r - q * b * b) / 2
    p = (-half + np.sqrt(half * half + b * b * q * r)) / (b * b)
    lqr = SpikingLQR(a * ONE, b * ONE, q * ONE, r * ONE)
    assert lqr.gain_matrix.item() == pytest.approx(a * b * p / (r + b * b * p), rel=1e-7)


@pytest.mark.parametrize("dt", [0.1, 0.001])
def test_no_gain_beside_it_costs_less(dt: float) -> None:
    """Change each number of the gain by 5 %: the cost of the whole movement rises."""
    A, B = _mass(dt)
    gain = SpikingLQR(A, B).gain_matrix
    steps = round(20 / dt)
    least = _cost(A, B, gain, steps)
    for change in ([[1.05, 1.0]], [[0.95, 1.0]], [[1.0, 1.05]], [[1.0, 0.95]]):
        assert _cost(A, B, gain * np.array(change), steps) > least


@pytest.mark.parametrize("dt", [0.1, 0.001])
def test_the_state_goes_to_zero_at_any_sampling_rate(dt: float) -> None:
    """The mass comes to rest within 20 seconds, sampled ten or a thousand times a second."""
    A, B = _mass(dt)
    lqr = SpikingLQR(A, B)
    x = np.array([10.0, 5.0])
    for _ in range(round(20 / dt)):
        x = A @ x + B @ lqr.control(x)
    assert np.linalg.norm(x) < 1e-3


@pytest.mark.parametrize(
    ("A", "B", "Q"),
    [
        pytest.param(np.eye(2), np.array([[1.0], [0.0]]), None, id="a-constant-state"),
        pytest.param(np.diag([1.1, 0.5]), np.array([[0.0], [1.0]]), None, id="a-growing-state"),
        pytest.param(ONE, ONE, 0 * ONE, id="a-constant-state-without-a-cost"),
    ],
)
def test_a_system_that_no_gain_settles_is_refused(
    A: np.ndarray[Any, Any], B: np.ndarray[Any, Any], Q: np.ndarray[Any, Any] | None
) -> None:
    """Refuse where the input does not reach a state, or its cost is zero."""
    with pytest.raises(ValueError, match="cannot make this system stable"):
        SpikingLQR(A, B, Q)


@pytest.mark.parametrize(
    ("A", "B", "R"),
    [
        pytest.param(0.5 * ONE, ONE, -3 * ONE, id="one-input"),
        pytest.param(np.diag([0.9, 0.8]), np.eye(2), np.diag([1.0, -10.0]), id="one-of-two-inputs"),
    ],
)
def test_a_cost_without_a_least_value_is_refused(
    A: np.ndarray[Any, Any], B: np.ndarray[Any, Any], R: np.ndarray[Any, Any]
) -> None:
    """Refuse a cost that falls without end as an input grows: no gain is the best one."""
    with pytest.raises(ValueError, match="the cost has no least value"):
        SpikingLQR(A, B, R=R)
