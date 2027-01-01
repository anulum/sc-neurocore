# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ODE Solver Suite

"""ODE solvers for neuron simulation.

Provides fixed-step (Euler, Heun, RK4), adaptive (Dormand-Prince RK45),
and exponential integrators for linear ODEs (exact LIF integration).
"""

from __future__ import annotations

import abc
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

# State vectors are dense float64 arrays throughout the solver suite.
Vector = NDArray[np.float64]


def _state_vector(y: Vector) -> Vector:
    """Copy a finite, nonempty vector before any solver or RHS can mutate it."""
    vector = np.asarray(y, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("state must be a nonempty one-dimensional vector")
    if not np.all(np.isfinite(vector)):
        raise ValueError("state must contain only finite values")
    return vector.copy()


def _step_input(y: Vector, t: float, dt: float) -> Vector:
    """Validate a forward step that can advance represented floating-point time."""
    vector = _state_vector(y)
    if not np.isfinite(t) or not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("time must be finite and dt finite and positive")
    if not np.isfinite(t + dt) or t + dt <= t:
        raise FloatingPointError("step cannot advance finite floating-point time")
    return vector


def _checked_rhs(f: Callable[[float, Vector], Vector], t: float, y: Vector) -> Vector:
    """Refuse non-finite stages and derivative arrays with mismatched shape."""
    if not np.all(np.isfinite(y)):
        raise FloatingPointError("non-finite solver stage state")
    derivative = np.asarray(f(t, y), dtype=np.float64)
    if derivative.shape != y.shape:
        raise ValueError("RHS shape must match the state vector")
    if not np.all(np.isfinite(derivative)):
        raise FloatingPointError("RHS returned non-finite derivatives")
    return derivative


class ODESolver(abc.ABC):
    """Base class for ODE solvers: dy/dt = f(t, y)."""

    @abc.abstractmethod
    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float] | tuple[Vector, float, float]:
        """Return state and used step, plus the next trial size for adaptive methods."""


class EulerSolver(ODESolver):
    """Forward Euler — O(h).

    y_{n+1} = y_n + h * f(t_n, y_n)
    """

    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float]:
        """Advance one forward-Euler step; return ``(y_new, dt_used)``."""
        return y + dt * f(t, y), dt


class HeunSolver(ODESolver):
    """Heun's method (improved Euler / explicit trapezoidal) — O(h²).

    k1 = f(t_n, y_n)
    k2 = f(t_n + h, y_n + h*k1)
    y_{n+1} = y_n + h/2 * (k1 + k2)
    """

    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float]:
        """Advance one Heun (improved-Euler) step; return ``(y_new, dt_used)``."""
        k1 = f(t, y)
        k2 = f(t + dt, y + dt * k1)
        return y + 0.5 * dt * (k1 + k2), dt


class RK4Solver(ODESolver):
    """Classical Runge-Kutta — O(h⁴).

    k1 = f(t, y)
    k2 = f(t + h/2, y + h/2 * k1)
    k3 = f(t + h/2, y + h/2 * k2)
    k4 = f(t + h, y + h * k3)
    y_{n+1} = y_n + h/6 * (k1 + 2*k2 + 2*k3 + k4)

    Reference: Kutta, W. (1901). Z. Math. Phys. 46:435–453.
    """

    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float]:
        """Advance one classical RK4 step; return ``(y_new, dt_used)``."""
        k1 = f(t, y)
        k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), dt


class DormandPrinceSolver(ODESolver):
    """Dormand-Prince adaptive RK45 — embedded pair for step-size control.

    Uses the 7-stage, 5th-order solution with a 4th-order embedded error
    estimate. Step size is adapted to maintain local truncation error
    below the specified tolerance.

    Reference: Dormand, J.R. & Prince, P.J. (1980). J. Comput. Appl. Math. 6:19–26.
    """

    # Butcher tableau coefficients
    _a2 = 1.0 / 5.0
    _a3 = 3.0 / 10.0
    _a4 = 4.0 / 5.0
    _a5 = 8.0 / 9.0

    _b21 = 1.0 / 5.0
    _b31, _b32 = 3.0 / 40.0, 9.0 / 40.0
    _b41, _b42, _b43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
    _b51, _b52, _b53, _b54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
    _b61, _b62, _b63, _b64, _b65 = (
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
    )

    # 5th-order weights
    _c1, _c3, _c4, _c5, _c6 = (
        35.0 / 384.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    )

    # Error weights (5th - 4th)
    _e1 = 71.0 / 57600.0
    _e3 = -71.0 / 16695.0
    _e4 = 71.0 / 1920.0
    _e5 = -17253.0 / 339200.0
    _e6 = 22.0 / 525.0
    _e7 = -1.0 / 40.0

    def __init__(
        self,
        atol: float = 1e-8,
        rtol: float = 1e-6,
        max_factor: float = 5.0,
        min_factor: float = 0.2,
        safety: float = 0.9,
        *,
        min_dt: float = 1e-15,
        max_rejects: int = 32,
    ) -> None:
        for value in (atol, rtol, max_factor, min_factor, safety, min_dt):
            if not np.isfinite(value):
                raise ValueError("adaptive solver parameters must be finite")
        if atol <= 0.0 or rtol < 0.0:
            raise ValueError("atol must be positive and rtol nonnegative")
        if not 0.0 < min_factor < 1.0 or max_factor < 1.0 or not 0.0 < safety < 1.0:
            raise ValueError("require 0 < min_factor,safety < 1 and max_factor >= 1")
        if min_dt <= 0.0:
            raise ValueError("min_dt must be positive")
        if isinstance(max_rejects, bool) or not isinstance(max_rejects, int) or max_rejects < 0:
            raise ValueError("max_rejects must be a nonnegative integer")
        self.atol = atol
        self.rtol = rtol
        self.max_factor = max_factor
        self.min_factor = min_factor
        self.safety = safety
        self.min_dt = min_dt
        self.max_rejects = max_rejects

    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float, float]:
        """Return ``(y_new, dt_used, dt_next)`` for a bounded adaptive RK45 step.

        Inputs must describe a finite forward step and a nonempty state vector.
        Every RHS result must match that vector and contain finite derivatives.
        ``min_dt`` bounds trial sizes; ``max_rejects`` bounds failed trials.
        Numerical exhaustion raises ``FloatingPointError`` without returning a
        partially advanced state. Invalid shapes or parameters raise ``ValueError``.
        """
        y = _step_input(y, t, dt)
        if dt < self.min_dt:
            raise FloatingPointError("trial step is below min_dt")
        rejects = 0
        while True:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                k1 = _checked_rhs(f, t, y)
                k2 = _checked_rhs(f, t + self._a2 * dt, y + dt * self._b21 * k1)
                k3 = _checked_rhs(f, t + self._a3 * dt, y + dt * (self._b31 * k1 + self._b32 * k2))
                k4 = _checked_rhs(
                    f,
                    t + self._a4 * dt,
                    y + dt * (self._b41 * k1 + self._b42 * k2 + self._b43 * k3),
                )
                k5 = _checked_rhs(
                    f,
                    t + self._a5 * dt,
                    y + dt * (self._b51 * k1 + self._b52 * k2 + self._b53 * k3 + self._b54 * k4),
                )
                k6 = _checked_rhs(
                    f,
                    t + dt,
                    y
                    + dt
                    * (
                        self._b61 * k1
                        + self._b62 * k2
                        + self._b63 * k3
                        + self._b64 * k4
                        + self._b65 * k5
                    ),
                )

                y5 = y + dt * (
                    self._c1 * k1 + self._c3 * k3 + self._c4 * k4 + self._c5 * k5 + self._c6 * k6
                )

                # Error estimate
                k7 = _checked_rhs(f, t + dt, y5)
                err = dt * (
                    self._e1 * k1
                    + self._e3 * k3
                    + self._e4 * k4
                    + self._e5 * k5
                    + self._e6 * k6
                    + self._e7 * k7
                )

                scale = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(y5))
                normalized = err / scale / np.sqrt(y.size)
                err_norm = float(np.hypot.reduce(normalized))

            if err_norm <= 1.0:
                if err_norm == 0.0:
                    factor = self.max_factor
                else:
                    factor = min(
                        self.max_factor, max(self.min_factor, self.safety * err_norm ** (-0.2))
                    )
                dt_next = max(self.min_dt, min(float(np.finfo(float).max), dt * factor))
                return y5, dt, dt_next
            rejects += 1
            if rejects >= self.max_rejects:
                raise FloatingPointError("adaptive step exhausted max_rejects rejections")
            factor = max(self.min_factor, self.safety * err_norm ** (-0.25))
            dt *= factor
            if dt < self.min_dt or t + dt <= t:
                raise FloatingPointError("adaptive rejection reached min_dt or time resolution")

    def integrate(
        self,
        f: Callable[[float, Vector], Vector],
        y0: Vector,
        t_span: tuple[float, float],
        dt0: float = 0.01,
    ) -> tuple[Vector, Vector]:
        """Integrate from the start of a span to exactly its end.

        Parameters
        ----------
        f : Callable[[float, Vector], Vector]
            Derivative of the state at a time and a state.
        y0 : Vector
            State at the start.
        t_span : tuple[float, float]
            Start and end of the integration.
        dt0 : float, default=0.01
            First trial step.

        Returns
        -------
        tuple[Vector, Vector]
            Times of the accepted steps, both ends included, and the state at each.

        Raises
        ------
        ValueError
            If a time or the first step is not finite, or the end lies before the start.
        """
        t0, tf = t_span
        if not np.isfinite(t0) or not np.isfinite(tf) or tf < t0:
            raise ValueError("t_span must contain finite, nondecreasing times")
        if not np.isfinite(dt0) or dt0 <= 0.0:
            raise ValueError("dt0 must be finite and positive")
        t = t0
        y = _state_vector(y0)
        dt = min(dt0, tf - t0)

        ts = [t]
        ys = [y.copy()]

        while t < tf:
            rest = tf - t
            # A rest that is too short for a step of its own goes into this step.
            if rest - dt < self.min_dt:
                dt = rest
            y_new, dt_used, dt_next = self.step(f, y, t, dt)
            # The sum of the time and the rest can miss the end by one rounding.
            t = tf if dt_used == rest else t + dt_used
            y = y_new
            dt = dt_next
            ts.append(t)
            ys.append(y.copy())

        return np.array(ts), np.array(ys)


class ExponentialEuler(ODESolver):
    """Exponential Euler for a leaky membrane: ``tau dy/dt = y_rest - y + r_m I``.

    The step is exact while the current ``I`` is constant:
    ``y(t+dt) = y_rest + (y(t) - y_rest) exp(-dt/tau) + r_m I (1 - exp(-dt/tau))``.

    The function given to :meth:`step` returns the current ``I``, and not the derivative that the
    other solvers ask for: the solver knows the leak from ``tau`` and ``y_rest``.

    Parameters
    ----------
    tau : float, default=20.0
        Time constant of the membrane, in the unit of the time.
    y_rest : float, default=-65.0
        Value at rest.
    r_m : float, default=1.0
        Resistance that turns the current into a shift of the steady value.
    """

    def __init__(self, tau: float = 20.0, y_rest: float = -65.0, r_m: float = 1.0) -> None:
        self.tau = tau
        self.y_rest = y_rest
        self.r_m = r_m

    def step(
        self,
        f: Callable[[float, Vector], Vector],
        y: Vector,
        t: float,
        dt: float,
    ) -> tuple[Vector, float]:
        """Advance one exponential-Euler step; return ``(y_new, dt_used)``.

        Parameters
        ----------
        f : Callable[[float, Vector], Vector]
            Input current at a time and a state.
        y : Vector
            State at the start of the step.
        t : float
            Time at the start of the step.
        dt : float
            Length of the step.

        Returns
        -------
        tuple[Vector, float]
            The state after the step and the length of the step.
        """
        decay = np.exp(-dt / self.tau)
        current = f(t, y)
        # Same arithmetic shape either way: scalar or ndarray `current`
        # both broadcast against (y - self.y_rest) * decay.
        y_new = self.y_rest + (y - self.y_rest) * decay + self.r_m * current * (1.0 - decay)
        return y_new, dt


def get_solver(name: str, **kwargs: Any) -> ODESolver:
    """Return an ODE solver instance selected by name.

    Parameters
    ----------
    name : str
        One of ``euler``, ``heun``, ``rk4``, ``dp45``, ``exponential_euler``, ``rosenbrock`` and
        ``rosenbrock_euler``, in any case.
    **kwargs : Any
        Options of that solver. The first three have none.

    Returns
    -------
    ODESolver
        The solver with these options.

    Raises
    ------
    ValueError
        If no solver has the name.

    Notes
    -----
    An option that the solver does not have ends in a ``TypeError``.
    """
    key = name.lower()
    if key == "euler":
        return EulerSolver(**kwargs)
    if key == "heun":
        return HeunSolver(**kwargs)
    if key == "rk4":
        return RK4Solver(**kwargs)
    if key == "dp45":
        return DormandPrinceSolver(**kwargs)
    if key == "exponential_euler":
        return ExponentialEuler(**kwargs)
    if key in {"rosenbrock", "rosenbrock_euler"}:
        from .stiff import RosenbrockEuler

        return RosenbrockEuler(**kwargs)
    raise ValueError(
        f"Unknown solver: {name!r}. Available: 'euler', 'heun', 'rk4', 'dp45', "
        "'exponential_euler', 'rosenbrock', 'rosenbrock_euler'."
    )
