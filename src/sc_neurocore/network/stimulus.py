# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stimulus sources: timed arrays, Poisson input, step currents

"""Stimulus sources for network simulations."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .population import Population


class TimedArray:
    """Time-varying current from a pre-computed array.

    Parameters
    ----------
    values : np.ndarray[Any, Any] | list[float]
        One current for each timestep, given to every neuron of the target, or one row for each
        timestep with a current for each neuron.
    dt : float, default=0.001
        Timestep the values were computed for, in seconds.
    """

    def __init__(self, values: np.ndarray[Any, Any] | list[float], dt: float = 0.001) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        self.dt = dt
        self.target: Population | None = None

    def get_current(self, t_step: int) -> float | np.ndarray[Any, Any]:
        """Return the current of a timestep.

        Parameters
        ----------
        t_step : int
            The timestep; after the last value, the last value stays.

        Returns
        -------
        float | np.ndarray[Any, Any]
            One current for the whole target, or one for each of its neurons.
        """
        idx = min(t_step, len(self.values) - 1)
        if self.values.ndim == 2:
            return np.array(self.values[idx])
        return float(self.values[idx])


class PoissonInput:
    """Random spikes at a fixed rate, each a current for one timestep.

    A source gives at most one spike in a timestep, with the probability
    ``rate_hz * dt``. Many sources of a low rate for each neuron come close to
    a Poisson process also when several spikes fall into one step.

    Parameters
    ----------
    n : int
        Neurons of the target that receive an input, the first ``n`` of them.
    rate_hz : float
        Mean rate of one source, in spikes per second.
    weight : float
        Current that one spike gives to its neuron.
    dt : float, default=0.001
        Timestep in seconds for :meth:`get_current` without a timestep of its own.
        A network hands over the timestep of its run.
    seed : int, default=42
        Seed of the random numbers. Two inputs with the same seed, rate and size
        give the same spikes; pass each input of a network its own.
    sources : int, default=1
        Independent sources for each neuron; the weights of their spikes add up.

    Raises
    ------
    ValueError
        If the rate is negative or not finite, or if there is less than one source.
    """

    def __init__(
        self,
        n: int,
        rate_hz: float,
        weight: float,
        dt: float = 0.001,
        seed: int = 42,
        sources: int = 1,
    ) -> None:
        if not np.isfinite(rate_hz) or rate_hz < 0:
            raise ValueError(f"rate_hz must be finite and not negative, got {rate_hz}")
        if sources < 1:
            raise ValueError(f"sources must be at least 1, got {sources}")
        self.n = n
        self.rate_hz = rate_hz
        self.weight = weight
        self.dt = dt
        self.sources = sources
        self._rng = np.random.default_rng(seed)
        self.target: Population | None = None

    def get_current(self, t_step: int, dt: float | None = None) -> np.ndarray[Any, Any]:
        """Draw the spikes of a timestep and return the current of each neuron.

        Parameters
        ----------
        t_step : int
            The timestep; the draw does not depend on it.
        dt : float | None, default=None
            Length of the timestep in seconds, or None for that of the construction.

        Returns
        -------
        np.ndarray[Any, Any]
            One current for each of the ``n`` neurons.

        Raises
        ------
        ValueError
            If a source would have to give more than one spike in the timestep.
        """
        step_dt = dt if dt is not None else self.dt
        p_spike = self.rate_hz * step_dt
        if p_spike > 1.0:
            raise ValueError(
                f"{self.rate_hz} spikes per second are more than one in a step of {step_dt} s; "
                "take a shorter step, or a lower rate with more sources"
            )
        if self.sources == 1:
            spikes = (self._rng.random(self.n) < p_spike).astype(np.float64)
        else:
            spikes = self._rng.binomial(self.sources, p_spike, self.n).astype(np.float64)
        return spikes * self.weight


class StepCurrent:
    """Rectangular step current between onset and offset timesteps.

    Parameters
    ----------
    onset : int
        First timestep with the current.
    offset : int
        First timestep after it.
    amplitude : float
        The current, the same for every neuron of the target.
    """

    def __init__(self, onset: int, offset: int, amplitude: float) -> None:
        self.onset = onset
        self.offset = offset
        self.amplitude = amplitude
        self.target: Population | None = None

    def get_current(self, t_step: int, dt: float = 0.001) -> float:
        """Return the current of a timestep.

        Parameters
        ----------
        t_step : int
            The timestep.
        dt : float, default=0.001
            Not used; onset and offset are counted in timesteps.

        Returns
        -------
        float
            The amplitude from the onset to before the offset, else 0.
        """
        if self.onset <= t_step < self.offset:
            return self.amplitude
        return 0.0
