# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spectra of the firing rate of spike trains

"""Fourier transform and power spectral density of the firing rate of spike trains.

The rate is the mean over the last steps divided by the length of a step. That mean takes away fast
rhythms: a window of 50 steps of 1 ms halves the power at 8.9 Hz and leaves nothing at 20 Hz and its
multiples. A window of one step gives the spectrum of the train itself.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._trains import as_channels, trailing_mean


def spike_fft(
    spikes: np.ndarray[Any, Any],
    dt: float = 0.001,
    window_size: int = 50,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the size of the Fourier transform of the firing rate.

    The sum over the steps is not divided by their number, so the values grow with the length of
    the recording. :func:`spike_power_spectrum` gives values that can be compared.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Trains of the shape (steps,) or (steps, channels).
    dt : float, default=0.001
        Length of a step in seconds.
    window_size : int, default=50
        Steps of the mean that makes the rate.

    Returns
    -------
    frequencies : np.ndarray[Any, Any]
        Frequencies from 0 to half of the steps per second, in Hz.
    magnitudes : np.ndarray[Any, Any]
        Size at each frequency in Hz, of the shape (frequencies,) or (frequencies, channels). The
        first one is the sum of the rate.

    Raises
    ------
    ValueError
        If the step is not positive and finite or the window is shorter than one step.
    """
    if not (dt > 0.0 and math.isfinite(dt)):
        raise ValueError(f"dt must be positive and finite, got {dt}")
    if window_size < 1:
        raise ValueError(f"window_size must be at least 1, got {window_size}")
    trains = as_channels(spikes)
    rates = trailing_mean(trains, window_size) / dt
    magnitudes = np.abs(np.fft.rfft(rates, axis=0))
    frequencies = np.fft.rfftfreq(len(trains), d=dt)
    return frequencies, magnitudes.reshape(len(frequencies), *np.shape(spikes)[1:])


def spike_power_spectrum(
    spikes: np.ndarray[Any, Any],
    dt: float = 0.001,
    window_size: int = 50,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the one-sided power spectral density of the firing rate.

    It is the periodogram without a taper: its sum times the distance of the frequencies is the
    mean of the squared rate. Its expected height does not depend on the length of the recording.
    With a window of one step a train of independent spikes has twice its rate at every frequency
    above 0, a little less when many steps hold a spike.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Trains of the shape (steps,) or (steps, channels).
    dt : float, default=0.001
        Length of a step in seconds.
    window_size : int, default=50
        Steps of the mean that makes the rate.

    Returns
    -------
    frequencies : np.ndarray[Any, Any]
        Frequencies from 0 to half of the steps per second, in Hz.
    density : np.ndarray[Any, Any]
        Squared rate for each hertz, in Hz, of the shape (frequencies,) or (frequencies,
        channels). The first one holds the mean rate.
    """
    frequencies, magnitudes = spike_fft(spikes, dt, window_size)
    steps = len(spikes)
    density = magnitudes**2 * (dt / steps)
    density[1 : (steps + 1) // 2] *= 2.0  # stands for the negative frequency too
    return frequencies, density
