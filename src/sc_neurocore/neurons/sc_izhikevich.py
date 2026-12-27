# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic Izhikevich neuron (software-only)

"""Stochastic Izhikevich neuron: the 2003 model with optional Gaussian noise on the voltage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ..constants import (
    IZH_A,
    IZH_B,
    IZH_C,
    IZH_D,
    IZH_SPIKE_THRESHOLD,
    LIF_DT,
)
from ..utils.rng import RNG
from .base import BaseNeuron

_LOST_STATE = "Izhikevich candidate state became non-finite"


@dataclass
class SCIzhikevichNeuron(BaseNeuron):
    """
    Stochastic Izhikevich neuron (software-only).

    Standard Izhikevich model (IEEE TNN 14(6), 2003):
    v' = 0.04*v^2 + 5*v + 140 - u + I
    u' = a*(b*v - u)

    After each step, Gaussian noise of standard deviation ``noise_std`` is added to v directly,
    not scaled by ``dt``. Then, when v >= 30 mV: spike, then v <- c, u <- u + d.

    Example
    -------
    >>> neuron = SCIzhikevichNeuron(noise_std=0.0)
    >>> spikes = [neuron.step(10.0) for _ in range(100)]
    >>> sum(spikes) > 0  # regular spiking with I=10
    True

    Attributes
    ----------
    a : float, default=IZH_A
        Rate of the recovery variable, 1/ms.
    b : float, default=IZH_B
        Sensitivity of the recovery variable to the potential.
    c : float, default=IZH_C
        Potential after a spike, mV.
    d : float, default=IZH_D
        Increment of the recovery variable at a spike.
    dt : float, default=LIF_DT
        Step, ms.
    noise_std : float, default=0.0
        Standard deviation of the noise that each step adds to the potential, mV.
    seed : int | None, default=None
        Seed of the noise generator.
    integrator : Literal['baseline_half_euler', 'rk4'], default='baseline_half_euler'
        ``baseline_half_euler`` preserves the historical two-half-step path, ``rk4`` is an explicit
        higher-order alternative path.
    """

    a: float = IZH_A
    b: float = IZH_B
    c: float = IZH_C
    d: float = IZH_D
    dt: float = LIF_DT
    noise_std: float = 0.0
    seed: int | None = None
    integrator: Literal["baseline_half_euler", "rk4"] = "baseline_half_euler"

    def __post_init__(self) -> None:
        """Check the parameters, seed the noise generator and start at ``v = c``, ``u = b * c``.

        Raises
        ------
        ValueError
            If ``integrator`` is neither ``"baseline_half_euler"`` nor ``"rk4"``, a parameter is
            non-finite, ``dt`` is not positive or ``noise_std`` is negative.
        """
        if self.integrator not in {"baseline_half_euler", "rk4"}:
            raise ValueError(f"Unsupported integrator for SCIzhikevichNeuron: {self.integrator}")
        for name in ("a", "b", "c", "d"):
            self._require_finite(name, getattr(self, name))
        self.dt = self._require_positive("dt", self.dt)
        self.noise_std = self._require_nonnegative("noise_std", self.noise_std)
        self._rng = RNG(self.seed)
        self.v: float = self.c
        self.u: float = self.b * self.c
        self.reset_state()

    @staticmethod
    def _require_finite(name: str, value: float) -> float:
        if not isinstance(value, int | float) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
        return float(value)

    @classmethod
    def _require_positive(cls, name: str, value: float) -> float:
        result = cls._require_finite(name, value)
        if result <= 0.0:
            raise ValueError(f"{name} must be positive")
        return result

    @classmethod
    def _require_nonnegative(cls, name: str, value: float) -> float:
        result = cls._require_finite(name, value)
        if result < 0.0:
            raise ValueError(f"{name} must be non-negative")
        return result

    def step(self, input_current: float) -> int:
        """Advance one step of ``dt`` with the given input.

        ``baseline_half_euler`` takes two Euler half-steps of ``dt / 2``, each computing both
        derivatives from one state; ``rk4`` takes one classical Runge-Kutta step. The noise is
        then added to ``v``, and ``v >= 30`` sets ``v`` to ``c`` and adds ``d`` to ``u``.
        A :class:`ValueError` says that the input is not finite.

        Parameters
        ----------
        input_current : float
            Input current ``I``.

        Returns
        -------
        int
            1 on a spike, else 0.

        Raises
        ------
        FloatingPointError
            If the potential or the recovery variable stops being finite, before or after the
            reset; ``v`` and ``u`` keep the values from before the step.
        """
        input_current = self._require_finite("input_current", input_current)
        advance = (
            self._half_euler_candidate
            if self.integrator == "baseline_half_euler"
            else self._rk4_candidate
        )
        try:
            v, u = advance(input_current)
        except OverflowError as error:
            raise FloatingPointError(_LOST_STATE) from error
        if self.noise_std > 0.0:
            v += float(self._rng.normal(0.0, self.noise_std))
        fired = v >= IZH_SPIKE_THRESHOLD
        after = u + self.d if fired else u
        if not (math.isfinite(v) and math.isfinite(u) and math.isfinite(after)):
            raise FloatingPointError(_LOST_STATE)
        self.v = self.c if fired else v
        self.u = after
        return int(fired)

    def _rhs(self, v: float, u: float, input_current: float) -> tuple[float, float]:
        dv = 0.04 * v**2 + 5.0 * v + 140.0 - u + input_current
        du = self.a * (self.b * v - u)
        return dv, du

    def _half_euler_candidate(self, input_current: float) -> tuple[float, float]:
        # Two half-steps for numerical stability on 0.04v² term.
        # Izhikevich (2003) recommends dt ≤ 0.5 ms; we split each dt into two.
        half_dt = self.dt * 0.5
        v, u = self.v, self.u
        for _ in range(2):
            dv, du = self._rhs(v, u, input_current)
            v += dv * half_dt
            u += du * half_dt
        return v, u

    def _rk4_candidate(self, input_current: float) -> tuple[float, float]:
        state = np.array([self.v, self.u], dtype=np.float64)

        def rhs(state_vec: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            dv, du = self._rhs(float(state_vec[0]), float(state_vec[1]), input_current)
            return np.array([dv, du], dtype=np.float64)

        # step() refuses what is not finite; a warning of NumPy would only come before it.
        with np.errstate(over="ignore", invalid="ignore"):
            k1 = rhs(state)
            k2 = rhs(state + 0.5 * self.dt * k1)
            k3 = rhs(state + 0.5 * self.dt * k2)
            k4 = rhs(state + self.dt * k3)
            state = state + (self.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return float(state[0]), float(state[1])

    def reset_state(self) -> None:
        """Return to ``v = c`` and ``u = b * c``; the noise generator keeps its position."""
        self.v = self.c  # membrane potential
        self.u = self.b * self.v  # recovery variable

    def get_state(self) -> dict[str, Any]:
        """Return ``v`` and ``u`` as floats."""
        return {"v": float(self.v), "u": float(self.u)}
