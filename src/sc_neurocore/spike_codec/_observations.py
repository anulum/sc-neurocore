# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Observed samples at codec entry points

"""Check missing values before conversion discards a NumPy mask."""

from __future__ import annotations

from typing import Any

import numpy as np


def observed_array(samples: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return sample values only if every observation is present.

    Parameters
    ----------
    samples : np.ndarray[Any, Any]
        Raster or waveform supplied to an encoder or ADC detector.

    Returns
    -------
    np.ndarray[Any, Any]
        Values in their original shape and dtype.

    Raises
    ------
    ValueError
        A mask marks at least one sample as missing.
    """
    if type(samples) is np.ndarray:
        return samples
    if np.ma.is_masked(samples):
        raise ValueError("codec input contains masked samples")
    return np.asarray(samples)
