# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Implicit ODE Solvers for Stiff Systems

"""A-stable and L-stable implicit solvers for stiff Hodgkin-Huxley-type ODEs.

HH-type gating variables have time constants spanning 0.1ms to 100ms,
producing stiffness ratios up to 1000:1. Explicit methods require tiny
steps; implicit methods remain stable with larger steps.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .ode import ODESolver, Vector, _checked_rhs, _step_input


def _finite_difference_jacobian(
    f: Callable[[float, Vector], Vector],
    t: float,
    y: Vector,
    f_y: Vector,
    epsilon: float,
) -> Vector:
    n = y.size
    jacobian = np.empty((n, n), dtype=np.float64)
    for col in range(n):
        delta = epsilon * max(1.0, abs(float(y[col])))
        shifted = y.copy()
        shifted[col] += delta
        jacobian[:, col] = (f(t, shifted) - f_y) / delta
    return jacobian


class RosenbrockEuler(ODESolver):
    """Linearly implicit one-stage Rosenbrock solver.

    The step solves ``(I - gamma*h*J) k = h*f(t, y)`` and returns
    ``y + k``. With ``gamma=1`` this is the Rosenbrock-Euler method:
    first-order, L-stable for linear stiff decay, and suitable as a
    stiffness-specific alternative path for small neuron state vectors.

    Reference: Hairer, E. & Wanner, G. (1996). Solving ODEs II. Springer.
    """

    def __init__(self, gamma: float = 1.0, jacobian_epsilon: float = 1e-6) -> None:
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if jacobian_epsilon <= 0.0:
            raise ValueError("jacobian_epsilon must be positive")
        self.gamma = gamma
        self.jacobian_epsilon = jacobian_epsilon

    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float]:
        """Advance one Rosenbrock-Euler step; return ``(y_new, dt_used)``."""
        y_vec = np.asarray(y, dtype=np.float64)
        f_y = np.asarray(f(t, y_vec), dtype=np.float64)
        jacobian = _finite_difference_jacobian(f, t, y_vec, f_y, self.jacobian_epsilon)
        system = np.eye(y_vec.size, dtype=np.float64) - self.gamma * dt * jacobian
        rhs = dt * f_y
        try:
            increment = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            increment = np.linalg.lstsq(system, rhs, rcond=None)[0]
        return y_vec + increment, dt


class _DampedNewtonSolver(ODESolver):
    """Solve a theta-method residual with finite differences and backtracking."""

    _theta: float

    def __init__(
        self,
        max_iterations: int = 10,
        tol: float = 1e-10,
        *,
        jacobian_epsilon: float = float(np.sqrt(np.finfo(float).eps)),
        max_backtracks: int = 20,
    ) -> None:
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer")
        if (
            isinstance(max_backtracks, bool)
            or not isinstance(max_backtracks, int)
            or max_backtracks < 0
        ):
            raise ValueError("max_backtracks must be a nonnegative integer")
        for value in (tol, jacobian_epsilon):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("tol and jacobian_epsilon must be finite and positive")
        self.max_iterations = max_iterations
        self.tol = tol
        self.jacobian_epsilon = jacobian_epsilon
        self.max_backtracks = max_backtracks

    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float]:
        """Return a converged implicit update or raise ``FloatingPointError``.

        The residual infinity norm must be at most ``tol``. Newton updates use
        a finite-difference Jacobian and at most ``max_backtracks`` halvings to
        reduce that norm. Non-finite trials are damped; singular systems, failed
        line searches and iteration exhaustion raise without returning an iterate.
        """
        y_vec = _step_input(y, t, dt)
        t_next = t + dt
        x = y_vec.copy()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            f_n = _checked_rhs(f, t, y_vec)
            base = y_vec + dt * (1.0 - self._theta) * f_n
            for _ in range(self.max_iterations):
                f_x = _checked_rhs(f, t_next, x)
                residual = x - base - dt * self._theta * f_x
                norm = float(np.max(np.abs(residual)))
                if norm <= self.tol:
                    return x, dt
                jacobian = _finite_difference_jacobian(
                    lambda time, state: _checked_rhs(f, time, state),
                    t_next,
                    x,
                    f_x,
                    self.jacobian_epsilon,
                )
                system = np.eye(x.size) - dt * self._theta * jacobian
                try:
                    increment = np.linalg.solve(system, -residual)
                except np.linalg.LinAlgError as exc:
                    raise FloatingPointError("singular Newton linear system") from exc
                damping = 1.0
                for _ in range(self.max_backtracks + 1):
                    try:
                        trial = x + damping * increment
                        f_trial = _checked_rhs(f, t_next, trial)
                        trial_residual = trial - base - dt * self._theta * f_trial
                        trial_norm = float(np.max(np.abs(trial_residual)))
                    except FloatingPointError:
                        damping *= 0.5
                        continue
                    if trial_norm < norm:
                        x = trial
                        break
                    damping *= 0.5
                else:
                    raise FloatingPointError("Newton line search failed to reduce residual")
                if trial_norm <= self.tol:
                    return x, dt
        raise FloatingPointError("Newton iterations did not converge")


class ImplicitEuler(_DampedNewtonSolver):
    """Backward Euler, a first-order L-stable theta method with theta=1.

    Solves ``y_new - y - dt*f(t+dt, y_new) = 0`` by damped Newton.
    ``max_iterations`` and ``tol`` retain their positional constructor meaning;
    optional ``jacobian_epsilon`` and ``max_backtracks`` control the numerical
    Jacobian and line search. Failure raises instead of returning a stale iterate.

    Reference: Hairer, E. & Wanner, G. (1996). Solving ODEs II. Springer.
    """

    _theta = 1.0


class TrapezoidalRule(_DampedNewtonSolver):
    """Trapezoidal (Crank-Nicolson), a second-order A-stable theta=1/2 method.

    Solves ``y_new-y-dt/2*(f(t,y)+f(t+dt,y_new)) = 0`` by damped Newton.
    Uses the same residual tolerance, iteration and line-search controls as
    ``ImplicitEuler``; non-convergence raises instead of returning an iterate.

    Reference: Crank, J. & Nicolson, P. (1947). Proc. Camb. Phil. Soc. 43:50–67.
    """

    _theta = 0.5
