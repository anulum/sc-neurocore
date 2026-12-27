# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Time scales of spike trains

"""Time scales of spike trains: the Haar transform, and marks of activity."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._trains import as_channels, trailing_mean


def spike_haar_transform(
    spikes: np.ndarray[Any, Any], n_scales: int = 4
) -> list[np.ndarray[Any, Any]]:
    """Return the redundant ("à trous") Haar wavelet transform of spike trains.

    With ``m[j]`` for the mean over the last ``2**j`` steps, the detail of scale ``j`` is
    ``m[j] - m[j + 1]``: half the difference between the means over the last ``2**j`` steps and
    the ``2**j`` steps before them. No value depends on later steps, and the sum of all arrays
    is the train. At the start of a train a mean is taken over the steps there are.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Trains of the shape (steps,) or (steps, channels).
    n_scales : int, default=4
        Number of details.

    Returns
    -------
    list[np.ndarray[Any, Any]]
        The details from the shortest scale to the longest, then the mean over the last
        ``2**n_scales`` steps, each of the shape of the trains.

    Raises
    ------
    ValueError
        If the number of scales is negative.

    References
    ----------
    F. Murtagh, J.-L. Starck, O. Renaud, "On neuro-wavelet modeling", Decision Support Systems 37
    (2004) 475–484.
    """
    if n_scales < 0:
        raise ValueError(f"n_scales must be at least 0, got {n_scales}")
    trains = as_channels(spikes)
    means = [trailing_mean(trains, 2**scale) for scale in range(n_scales + 1)]
    details = [short - long for short, long in zip(means, means[1:], strict=False)]
    return [part.reshape(np.shape(spikes)) for part in (*details, means[-1])]


def spike_wavelet_decompose(
    spikes: np.ndarray[Any, Any],
    n_scales: int = 4,
    base_window: int = 4,
) -> list[np.ndarray[Any, Any]]:
    """Mark where spike trains are active at several time scales.

    Scale 0 is the mean over the last ``base_window`` steps. Each further scale is the size of the
    difference between the means over one window and over the double one. A step is marked when the
    value exceeds half of its mean over all steps and channels. The marks are no wavelet transform
    and do not give the train back; :func:`spike_haar_transform` does.

    Parameters
    ----------
    spikes : np.ndarray[Any, Any]
        Trains of the shape (steps,) or (steps, channels).
    n_scales : int, default=4
        Number of scales.
    base_window : int, default=4
        Steps of the shortest mean.

    Returns
    -------
    list[np.ndarray[Any, Any]]
        For each scale zeros and ones of the shape of the trains.

    Raises
    ------
    ValueError
        If the number of scales is negative or the window is shorter than one step.
    """
    if n_scales < 0 or base_window < 1:
        raise ValueError("n_scales must be at least 0 and base_window at least 1")
    trains = as_channels(spikes)
    means = [trailing_mean(trains, base_window * 2**scale) for scale in range(n_scales)]
    bands = means[:1] + [
        np.abs(short - long) for short, long in zip(means, means[1:], strict=False)
    ]
    return [
        (band > max(band.mean() * 0.5, 1e-8)).astype(np.int8).reshape(np.shape(spikes))
        for band in bands
    ]
