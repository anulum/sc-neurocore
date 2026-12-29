# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ODE Solver Suite

"""Bounded public adaptive-solver failure and time-progress contracts."""

from __future__ import annotations

import os
import subprocess
import sys

from typing import Any

import numpy as np
import pytest

from sc_neurocore.solvers.ode import DormandPrinceSolver, Vector
from tools.host_limits import time_limit


def test_nonfinite_rhs_bounded() -> None:
    """Non-finite derivatives raise promptly instead of rejecting forever."""
    script = """
import numpy as np
from sc_neurocore.solvers.ode import DormandPrinceSolver, Vector
try:
    DormandPrinceSolver().step(lambda t, y: np.full_like(y, np.nan), np.ones(1), 0.0, 0.1)
except FloatingPointError:
    print('bounded numerical failure')
else:
    raise AssertionError('non-finite RHS accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=True,
    )
    assert result.stdout.strip() == "bounded numerical failure"


def test_max_rejects_is_bounded() -> None:
    """A finite trial budget terminates a rejected but otherwise finite ODE."""
    solver = DormandPrinceSolver(atol=1e-15, rtol=0.0, max_rejects=0)
    with pytest.raises(FloatingPointError, match="reject"):
        solver.step(lambda t, y: -y, np.ones(1), 0.0, 1.0)


@pytest.mark.parametrize(
    "options",
    [
        {"atol": np.nan},
        {"rtol": np.inf},
        {"max_factor": np.inf},
        {"min_factor": np.nan},
        {"safety": np.inf},
        {"min_dt": np.nan},
        {"atol": 0.0},
        {"rtol": -1.0},
        {"min_factor": 0.0},
        {"min_factor": 1.0},
        {"max_factor": 0.5},
        {"safety": 0.0},
        {"safety": 1.0},
        {"min_dt": 0.0},
        {"max_rejects": -1},
        {"max_rejects": True},
        {"max_rejects": 1.5},
    ],
)
def test_invalid_adaptive_configuration(options: dict[str, Any]) -> None:
    """Reject invalid tolerances, contraction controls and finite trial budgets."""
    with pytest.raises(ValueError):
        DormandPrinceSolver(**options)


@pytest.mark.parametrize("state", [np.array([]), np.ones((1, 1)), np.array([np.inf])])
def test_invalid_state_rejected(state: Vector) -> None:
    """Malformed and non-finite states are rejected before the RHS runs."""
    with pytest.raises(ValueError, match="state"):
        DormandPrinceSolver().step(lambda t, y: -y, state, 0.0, 0.1)


@pytest.mark.parametrize("time,dt", [(np.nan, 0.1), (0.0, np.inf), (0.0, 0.0), (0.0, -1.0)])
def test_invalid_step_parameters(time: float, dt: float) -> None:
    """Refuse non-finite times and nonpositive steps rather than stagnating."""
    with pytest.raises(ValueError):
        DormandPrinceSolver().step(lambda t, y: -y, np.ones(1), time, dt)


@pytest.mark.parametrize("time,dt", [(1e20, 0.1), (1e308, 1e308)])
def test_unrepresentable_time_progress(time: float, dt: float) -> None:
    """Raise when floating-point time would remain unchanged or overflow."""
    with pytest.raises(FloatingPointError, match="time"):
        DormandPrinceSolver().step(lambda t, y: -y, np.ones(1), time, dt)


def test_rejection_minimum_step_and_budget() -> None:
    """Both the minimum trial size and a multi-rejection budget terminate clearly."""
    with pytest.raises(FloatingPointError, match="min_dt"):
        DormandPrinceSolver(min_dt=0.5, atol=1e-15, rtol=0).step(
            lambda t, y: -y, np.ones(1), 0, 1.0
        )
    with pytest.raises(FloatingPointError, match="min_dt"):
        DormandPrinceSolver(min_dt=0.5).step(lambda t, y: -y, np.ones(1), 0, 0.1)
    with pytest.raises(FloatingPointError, match="reject"):
        DormandPrinceSolver(max_rejects=2, atol=1e-300, rtol=0).step(
            lambda t, y: -y, np.ones(1), 0, 1.0
        )


def test_rhs_shape_and_later_nonfinite_derivatives() -> None:
    """Check derivative shape and finiteness at later RK stages, not only k1."""
    with pytest.raises(ValueError, match="RHS shape"):
        DormandPrinceSolver().step(lambda t, y: np.ones(2), np.ones(1), 0, 0.1)
    with pytest.raises(FloatingPointError, match="RHS"):
        DormandPrinceSolver().step(
            lambda t, y: -y if t == 0 else np.full_like(y, np.inf), np.ones(1), 0, 0.1
        )


def test_rhs_state_mutation_cannot_return_nonfinite_stage() -> None:
    """A broken RHS mutating its input cannot leak a non-finite accepted state."""

    def mutating_rhs(time: float, state: Vector) -> Vector:
        state[:] = np.nan
        return np.zeros_like(state)

    initial = np.ones(1)
    with pytest.raises(FloatingPointError, match="stage"):
        DormandPrinceSolver().step(mutating_rhs, initial, 0, 0.1)
    np.testing.assert_array_equal(initial, [1.0])


def test_next_step_remains_finite_at_extreme_magnitude() -> None:
    """A zero-error accepted step cannot return an infinite proposed next size."""
    state, used, following = DormandPrinceSolver().step(
        lambda t, y: np.zeros_like(y), np.ones(1), 0, 1e308
    )
    np.testing.assert_array_equal(state, [1.0])
    assert used == 1e308
    assert np.isfinite(following)


@pytest.mark.parametrize(
    "span,dt",
    [
        ((np.nan, 1.0), 0.1),
        ((0.0, np.inf), 0.1),
        ((1.0, 0.0), 0.1),
        ((0.0, 1.0), 0.0),
        ((0.0, 1.0), np.nan),
    ],
)
def test_integrate_rejects_invalid_span_and_initial_size(
    span: tuple[float, float], dt: float
) -> None:
    """Invalid integration intervals cannot produce an unbounded outer loop."""
    with pytest.raises(ValueError):
        DormandPrinceSolver().integrate(lambda t, y: -y, np.ones(1), span, dt)


def test_zero_length_integration_returns_only_initial_state() -> None:
    """A valid zero-length interval returns the initial sample without RHS work."""
    times, states = DormandPrinceSolver().integrate(lambda t, y: -y, np.array([2.0]), (1.0, 1.0))
    np.testing.assert_array_equal(times, [1.0])
    np.testing.assert_array_equal(states, [[2.0]])


def test_rejection_cannot_stagnate_represented_time() -> None:
    """A rejected large-time step stops when its reduced size cannot advance time."""
    with pytest.raises(FloatingPointError, match="resolution"):
        DormandPrinceSolver().step(lambda t, y: -y, np.ones(1), 1e20, 1e5)


def test_rejection_budget_counts_failed_trials() -> None:
    """The configured budget bounds actual seven-stage failed RK trials."""
    calls = 0

    def rhs(time: float, state: Vector) -> Vector:
        nonlocal calls
        calls += 1
        return -state

    with pytest.raises(FloatingPointError, match="reject"):
        DormandPrinceSolver(max_rejects=3, atol=1e-300, rtol=0).step(rhs, np.ones(1), 0, 1.0)
    assert calls == 21
