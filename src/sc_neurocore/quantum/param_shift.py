# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Gradient via parameter-shift rule

"""Gradients of a circuit's expectation value from two shifted evaluations.

The rule is exact for a parameter that enters the circuit through one gate
exp(-i θ P / 2) with a Pauli operator P. A gradient of n parameters takes 2 n
circuit evaluations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def parameter_shift_gradient(
    circuit_fn: Callable[[np.ndarray[Any, Any]], float],
    params: np.ndarray[Any, Any],
    shift: float = float(np.pi / 2),
) -> np.ndarray[Any, Any]:
    """Return the gradient of a circuit function by the parameter-shift rule.

    f'(θ_i) = [f(θ_i + s) - f(θ_i - s)] / (2 sin(s))

    Parameters
    ----------
    circuit_fn : Callable[[np.ndarray[Any, Any]], float]
        Expectation value of the circuit for a parameter vector.
    params : np.ndarray[Any, Any]
        One-dimensional parameter vector, integers included. It is not changed.
    shift : float, default=float(np.pi / 2)
        The shift s in radians. Its sine must not be zero.

    Returns
    -------
    np.ndarray[Any, Any]
        One derivative for each parameter.

    Raises
    ------
    ValueError
        If the shift is not finite or is a multiple of pi, whose sine is zero.
    """
    # The sine of a multiple of pi is zero only up to the rounding of pi itself.
    if not np.isfinite(shift) or abs(np.sin(shift)) <= np.spacing(abs(shift)):
        raise ValueError(f"shift must be finite and no multiple of pi, got {shift}")
    start = np.array(params, dtype=float)
    grad = np.zeros_like(start)
    denom = 2.0 * np.sin(shift)
    for i in range(len(start)):
        p_plus = start.copy()
        p_minus = start.copy()
        p_plus[i] += shift
        p_minus[i] -= shift
        grad[i] = (circuit_fn(p_plus) - circuit_fn(p_minus)) / denom
    return grad


class ParameterShiftOptimizer:
    """Plain gradient descent on a circuit function.

    Parameters
    ----------
    circuit_fn : Callable[[np.ndarray[Any, Any]], float]
        Expectation value to minimise, for a parameter vector.
    n_params : int
        Number of circuit parameters. Kept for the caller; the steps do not read it.
    lr : float, default=0.01
        Learning rate, the factor on the gradient in every step.
    """

    def __init__(
        self,
        circuit_fn: Callable[[np.ndarray[Any, Any]], float],
        n_params: int,
        lr: float = 0.01,
    ) -> None:
        self.circuit_fn = circuit_fn
        self.n_params = n_params
        self.lr = lr

    def compute_gradient(self, params: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the parameter-shift gradient with a shift of half pi.

        Parameters
        ----------
        params : np.ndarray[Any, Any]
            Parameter vector to differentiate at.

        Returns
        -------
        np.ndarray[Any, Any]
            One derivative for each parameter.
        """
        return parameter_shift_gradient(self.circuit_fn, params)

    def step(self, params: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the parameters after one descent step.

        Parameters
        ----------
        params : np.ndarray[Any, Any]
            Parameter vector before the step. It is not changed.

        Returns
        -------
        np.ndarray[Any, Any]
            A new vector, moved against the gradient by the learning rate.
        """
        grad = self.compute_gradient(params)
        updated: np.ndarray[Any, Any] = params - self.lr * grad
        return updated
