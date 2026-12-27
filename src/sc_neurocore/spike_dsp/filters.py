# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Filters that take spikes and return spikes

"""Filters that take spike trains and return spike trains.

Both compute a sum of weighted spikes and fire where it reaches a threshold. The weights and the sum
are floating-point numbers. An input is 0 or 1, so a circuit needs adders and no multipliers for the
weights; the package has no such circuit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._trains import as_channels


@dataclass
class SpikeFIR:
    """Fire where the weighted sum of the last spikes reaches a threshold.

    The output at step ``t`` is 1 when the sum of ``coefficients[k] * spikes[t - k]`` is at least
    the threshold. Steps before the start of the train count as silent.

    Attributes
    ----------
    coefficients : np.ndarray[Any, Any]
        Weights of a spike by its age in steps, from 0.
    threshold : float, default=0.5
        Least sum that fires.
    """

    coefficients: np.ndarray[Any, Any]
    threshold: float = 0.5

    def filter(self, spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the trains after the filter.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Trains of the shape (steps,) or (steps, channels).

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones of the same shape.

        Raises
        ------
        ValueError
            If the weights are no finite, non-empty row or the threshold is not a number.
        """
        weights = np.asarray(self.coefficients, dtype=np.float64)
        if weights.ndim != 1 or not weights.size or not np.isfinite(weights).all():
            raise ValueError("coefficients must be a row of at least one finite number")
        if math.isnan(self.threshold):
            raise ValueError("threshold must be a number")
        trains = as_channels(spikes)
        sums = np.zeros_like(trains)
        for age, weight in enumerate(weights[: len(trains)]):
            sums[age:] += weight * trains[: len(trains) - age]
        return (sums >= self.threshold).astype(np.int8).reshape(np.shape(spikes))


@dataclass
class SpikeIIR:
    """Fire like a leaky integrator that a spike drives and that starts again at 0.

    In each step the state is multiplied by ``decay`` and grows by ``gain`` for a spike. Where it
    reaches the threshold the output is 1 and the state returns to 0. The reset makes the filter a
    leaky integrate-and-fire neuron and no linear filter.

    Attributes
    ----------
    decay : float, default=0.9
        Part of the state that is left after a step, from 0 to 1.
    threshold : float, default=1.0
        Least state that fires, above 0.
    gain : float, default=0.5
        What a spike adds.
    """

    decay: float = 0.9
    threshold: float = 1.0
    gain: float = 0.5

    def filter(self, spikes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the trains after the filter.

        Parameters
        ----------
        spikes : np.ndarray[Any, Any]
            Trains of the shape (steps,) or (steps, channels).

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones of the same shape.

        Raises
        ------
        ValueError
            If the decay is outside 0 to 1, the threshold not above 0 or the gain not finite.
        """
        if not 0.0 <= self.decay <= 1.0:
            raise ValueError(f"decay must lie from 0 to 1, got {self.decay}")
        if not self.threshold > 0.0 or not math.isfinite(self.gain):
            raise ValueError("threshold must be above 0 and gain finite")
        trains = as_channels(spikes)
        state = np.zeros(trains.shape[1])
        output = np.zeros(trains.shape, dtype=np.int8)
        for step, arriving in enumerate(trains):
            state = self.decay * state + self.gain * arriving
            fires = state >= self.threshold
            output[step] = fires
            state[fires] = 0.0
        return output.reshape(np.shape(spikes))


def spike_convolve(
    spikes: np.ndarray[Any, Any], kernel: np.ndarray[Any, Any], threshold: float = 0.5
) -> np.ndarray[Any, Any]:
    """Convolve trains with a kernel and fire where the result reaches a threshold.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Trains of the shape (steps,) or (steps, channels).
    kernel : np.ndarray[Any, Any]
        Weights of a spike by its age in steps, from 0.
    threshold : float, default=0.5
        Least value that fires.

    Returns
    -------
    np.ndarray[Any, Any]
        Zeros and ones of the shape of the trains. The end of the convolution, after the last
        step, is left out.
    """
    return SpikeFIR(coefficients=kernel, threshold=threshold).filter(spikes)
