# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Check of the input traces of the neuron backends

"""One check for the input traces of the neuron backends."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def finite_vector(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Return ``values`` as one contiguous row of finite 64-bit numbers.

    Parameters
    ----------
    values : npt.ArrayLike
        The trace as the caller gave it; a single number is a trace of one sample.
    name : str
        Name of the argument, for the refusal.

    Returns
    -------
    npt.NDArray[np.float64]
        The trace, a copy when the given array is not contiguous or of another type.

    Raises
    ------
    ValueError
        If the array has more than one dimension or holds a value that is not finite.
    """
    vector = np.ascontiguousarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional: got shape {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


__all__ = ["finite_vector"]
