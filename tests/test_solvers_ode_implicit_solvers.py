# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestImplicitSolvers from former test_solvers_ode.py

"""Focused suite: TestImplicitSolvers from former test_solvers_ode.py."""

from __future__ import annotations

import math
import numpy as np
import pytest
from sc_neurocore.solvers import (
    ImplicitEuler,
    RosenbrockEuler,
    TrapezoidalRule,
)
from tests.solvers_ode_support import (
    decay_ode,
    stiff_ode,
)


class TestImplicitSolvers:
    """Implicit and linearly implicit solvers for stiff problems."""

    def test_rosenbrock_euler_stable_for_stiff(self) -> None:
        """Rosenbrock-Euler stays stable on a stiff decay."""
        solver = RosenbrockEuler()
        y = np.array([1.0])
        dt = 0.01
        for _ in range(10):
            y, _ = solver.step(stiff_ode, y, 0.0, dt)
        assert 0.0 <= y[0] < 1e-8

    def test_rosenbrock_euler_rejects_invalid_parameters(self) -> None:
        """Invalid Rosenbrock parameters are rejected."""
        with pytest.raises(ValueError, match="gamma must be positive"):
            RosenbrockEuler(gamma=0.0)
        with pytest.raises(ValueError, match="jacobian_epsilon must be positive"):
            RosenbrockEuler(jacobian_epsilon=0.0)

    def test_rosenbrock_euler_falls_back_to_lstsq_on_singular_system(self) -> None:
        """A singular Newton system falls back to least squares.

        For ``y' = 2 y`` and a difference step that is a power of two the
        Jacobian is exactly 2, so with ``gamma * dt = 1/2`` the one-by-one
        system is exactly zero. The least-squares increment of such a system
        is zero.
        """
        solver = RosenbrockEuler(gamma=1.0, jacobian_epsilon=2.0**-20)
        with pytest.raises(np.linalg.LinAlgError):
            np.linalg.solve(np.eye(1) - 0.5 * np.array([[2.0]]), np.array([1.0]))
        y_new, dt_used = solver.step(lambda _t, y: 2.0 * y, np.array([1.0]), 0.0, 0.5)
        assert y_new.tolist() == [1.0]
        assert dt_used == 0.5

    def test_implicit_euler_stable_for_stiff(self) -> None:
        """Implicit Euler stays stable on a stiff decay."""
        solver = ImplicitEuler(max_iterations=50)
        y = np.array([1.0])
        dt = 0.001
        for _ in range(1000):
            y, _ = solver.step(stiff_ode, y, 0.0, dt)
        assert abs(y[0]) < 1e-3  # decayed

    def test_trapezoidal_stable_for_stiff(self) -> None:
        """The trapezoidal rule stays stable on a stiff decay."""
        solver = TrapezoidalRule(max_iterations=50)
        y = np.array([1.0])
        dt = 0.001
        for _ in range(1000):
            y, _ = solver.step(stiff_ode, y, 0.0, dt)
        assert abs(y[0]) < 1e-3

    def test_trapezoidal_more_accurate_than_implicit_euler(self) -> None:
        """The trapezoidal rule beats implicit Euler."""
        y0 = np.array([1.0])
        dt = 0.01
        exact = math.exp(-10.0)  # t=10*dt=0.1 for standard decay
        n = 10

        ye = y0.copy()
        ie = ImplicitEuler()
        for _ in range(n):
            ye, _ = ie.step(decay_ode, ye, 0.0, dt)

        yt = y0.copy()
        tr = TrapezoidalRule()
        for _ in range(n):
            yt, _ = tr.step(decay_ode, yt, 0.0, dt)

        assert abs(yt[0] - exact) < abs(ye[0] - exact)
