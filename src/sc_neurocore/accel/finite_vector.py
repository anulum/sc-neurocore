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

#: The largest count that a C ``int`` carries to a kernel.
C_INT_MAX = (1 << 31) - 1


def finite_vector(
    values: npt.ArrayLike, name: str, longest: int | None = None
) -> npt.NDArray[np.float64]:
    """Return ``values`` as one contiguous row of finite 64-bit numbers.

    Parameters
    ----------
    values : npt.ArrayLike
        The trace as the caller gave it; a single number is a trace of one sample.
    name : str
        Name of the argument, for the refusal.
    longest : int | None, default=None
        The largest number of samples that the kernel can count. A longer trace is refused before it is copied.

    Returns
    -------
    npt.NDArray[np.float64]
        The trace, a copy when the given array is not contiguous or of another type.

    Raises
    ------
    ValueError
        If the array has more than one dimension, is too long or holds a value that is not finite.
    """
    given = np.asarray(values)
    if longest is not None and given.size > longest:
        raise ValueError(f"{name} length must be at most {longest}: got {given.size}")
    vector = np.ascontiguousarray(given, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional: got shape {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


__all__ = ["C_INT_MAX", "finite_vector"]
