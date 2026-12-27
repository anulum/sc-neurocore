# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shapes and moving means of spike trains

"""What the filters, spectra and decompositions of spike trains share."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def as_channels(spikes: np.ndarray[Any, Any]) -> npt.NDArray[np.float64]:
    """Return the trains as steps times channels, or refuse what is no train."""
    trains = np.asarray(spikes, dtype=np.float64)
    if trains.ndim not in (1, 2) or trains.shape[0] == 0:
        raise ValueError(
            f"spikes must have the shape (steps,) or (steps, channels), got {trains.shape}"
        )
    if not np.isfinite(trains).all():
        raise ValueError("spikes must be finite")
    return trains.reshape(trains.shape[0], -1)


def trailing_mean(trains: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    """Return the mean over the last ``window`` steps, at the start over the steps there are."""
    steps = np.arange(1, trains.shape[0] + 1)
    sums = np.concatenate([np.zeros((1, trains.shape[1])), np.cumsum(trains, axis=0)])
    first = np.maximum(steps - window, 0)
    means: npt.NDArray[np.float64] = (sums[steps] - sums[first]) / (steps - first)[:, np.newaxis]
    return means
