# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ODE Solver Suite

"""Analytic stiff-system and damped nonlinear implicit-step witnesses."""

from __future__ import annotations

from collections.abc import Callable

from typing import Any

import numpy as np
import pytest

from sc_neurocore.solvers.ode import Vector
from sc_neurocore.solvers.stiff import ImplicitEuler, TrapezoidalRule


@pytest.mark.parametrize("solver_type,theta", [(ImplicitEuler, 1.0), (TrapezoidalRule, 0.5)])
@pytest.mark.parametrize("rate", [-1000.0, -1e6])
def test_newton_solves_stiff_linear(
    solver_type: type[ImplicitEuler] | type[TrapezoidalRule], theta: float, rate: float
) -> None:
    """Stiff scalar steps match each method's exact rational stability function."""
    solver = solver_type()
    initial = np.array([1.0, 2.0])
    dt = 0.01
    actual, used = solver.step(lambda t, y: rate * y, initial, 0.0, dt)
    expected = initial * (1.0 + (1.0 - theta) * dt * rate) / (1.0 - theta * dt * rate)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)
    np.testing.assert_array_equal(initial, [1.0, 2.0])
    assert used == dt


@pytest.mark.parametrize("solver_type,theta", [(ImplicitEuler, 1.0), (TrapezoidalRule, 0.5)])
def test_updated_solution_is_returned(
    solver_type: type[ImplicitEuler] | type[TrapezoidalRule], theta: float
) -> None:
    """A successful single Newton update returns the new analytic solution."""
    actual, _ = solver_type(max_iterations=1).step(lambda t, y: -10.0 * y, np.ones(1), 0.0, 1.0)
    expected = (1.0 - 10.0 * (1.0 - theta)) / (1.0 + 10.0 * theta)
    np.testing.assert_allclose(actual, [expected], atol=1e-9)


@pytest.mark.parametrize("solver_type,theta", [(ImplicitEuler, 1.0), (TrapezoidalRule, 0.5)])
def test_coupled_stiff_matrix(
    solver_type: type[ImplicitEuler] | type[TrapezoidalRule], theta: float
) -> None:
    """A coupled two-component Jacobian matches the analytic theta update."""
    matrix = np.array([[-1000.0, 80.0], [40.0, -2000.0]])
    initial = np.array([1.0, 2.0])
    dt = 0.1
    expected = np.linalg.solve(
        np.eye(2) - theta * dt * matrix, (np.eye(2) + (1 - theta) * dt * matrix) @ initial
    )
    actual, _ = solver_type().step(lambda t, y: matrix @ y, initial, 0, dt)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("solver_type,theta", [(ImplicitEuler, 1.0), (TrapezoidalRule, 0.5)])
@pytest.mark.parametrize("field,root", [(np.arctan, 0.0), (np.log, 1.0)])
def test_damping_recovers_overshooting_newton_step(
    solver_type: type[ImplicitEuler] | type[TrapezoidalRule],
    theta: float,
    field: Callable[[Vector], Vector],
    root: float,
) -> None:
    """Backtracking handles worse full steps and non-finite domain excursions."""
    initial = np.array([10.0])
    constant = -10.0 - (1 - theta) / theta * (10.0 - float(field(np.array([10.0]))[0]))
    solver = solver_type(max_iterations=40)
    actual, _ = solver.step(lambda t, y: (y - field(y)) / theta + constant, initial, 0, 1.0)
    np.testing.assert_allclose(actual, [root], atol=1e-8)


@pytest.mark.parametrize("solver_type,theta", [(ImplicitEuler, 1.0), (TrapezoidalRule, 0.5)])
def test_singular_residual_equation_fails(
    solver_type: type[ImplicitEuler] | type[TrapezoidalRule], theta: float
) -> None:
    """An inconsistent singular implicit equation raises instead of returning a guess."""
    with pytest.raises(FloatingPointError, match="singular"):
        solver_type().step(lambda t, y: (y + 1.0) / theta, np.zeros(1), 0, 1.0)


@pytest.mark.parametrize("solver_type,theta", [(ImplicitEuler, 1.0), (TrapezoidalRule, 0.5)])
def test_iteration_and_backtracking_exhaustion(
    solver_type: type[ImplicitEuler] | type[TrapezoidalRule], theta: float
) -> None:
    """Bounded nonlinear failures do not silently return non-converged iterates."""
    with pytest.raises(FloatingPointError, match="converge"):
        solver_type(max_iterations=1).step(lambda t, y: -(y**3), np.ones(1), 0, 1.0)
    constant = -10.0 - (1 - theta) / theta * (10.0 - np.arctan(10.0))
    with pytest.raises(FloatingPointError, match="line search"):
        solver_type(max_backtracks=0).step(
            lambda t, y: (y - np.arctan(y)) / theta + constant, np.array([10.0]), 0, 1.0
        )


@pytest.mark.parametrize(
    "options",
    [
        {"max_iterations": 0},
        {"max_iterations": True},
        {"max_iterations": 1.5},
        {"max_backtracks": -1},
        {"max_backtracks": True},
        {"max_backtracks": 0.5},
        {"tol": 0},
        {"tol": np.nan},
        {"jacobian_epsilon": 0},
        {"jacobian_epsilon": np.inf},
    ],
)
def test_invalid_newton_configuration(options: dict[str, Any]) -> None:
    """Reject invalid Newton budgets and derivative/tolerance scales up front."""
    with pytest.raises(ValueError):
        ImplicitEuler(**options)


def test_invalid_jacobian_rhs_and_zero_residual() -> None:
    """Reject an undefined perturbed derivative and accept an exact initial root."""
    with pytest.raises(FloatingPointError, match="RHS"):
        ImplicitEuler().step(lambda t, y: np.where(y == 1.0, -y, np.nan), np.ones(1), 0, 0.1)
    result, _ = ImplicitEuler().step(lambda t, y: np.zeros_like(y), np.array([2.0]), 0, 0.1)
    np.testing.assert_array_equal(result, [2.0])
