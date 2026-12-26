# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — exact conversion to fixed-width integer codes

"""Convert numbers to the integer width of a kernel without changing any of them.

NumPy converts silently: ``40000`` stored as ``int16`` is ``-25536`` and ``1.7`` stored as an integer is ``1``. A
fixed-point kernel then computes with another number than the caller gave. :func:`integer_codes` refuses such a value.
"""

from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

IntegerCode = TypeVar("IntegerCode", bound=np.signedinteger[Any])


def integer_codes(
    values: npt.ArrayLike, dtype: type[IntegerCode], name: str
) -> npt.NDArray[IntegerCode]:
    """Return ``values`` as a flat contiguous array of ``dtype`` holding the same numbers.

    Parameters
    ----------
    values : npt.ArrayLike
        Whole numbers of any type and shape; a single number is a row of one.
    dtype : type[IntegerCode]
        Signed NumPy integer type the kernel reads.
    name : str
        What the numbers are, for the refusal.

    Returns
    -------
    npt.NDArray[IntegerCode]
        The numbers in row-major order; ``values`` itself when it already has that form.

    Raises
    ------
    ValueError
        If a number is not whole or does not fit ``dtype``.
    """
    given = np.atleast_1d(np.asarray(values))
    if np.can_cast(given.dtype, dtype):
        return np.ascontiguousarray(given, dtype=dtype).reshape(-1)
    bounds = np.iinfo(dtype)
    # A float cannot hold the largest 64-bit integer, but it holds the first number above it.
    if np.all((given >= bounds.min) & (given < -bounds.min)):
        codes = np.ascontiguousarray(given, dtype=dtype)
        if np.array_equal(codes, given):
            return codes.reshape(-1)
    raise ValueError(f"{name} must be whole numbers from {bounds.min} to {bounds.max}")


__all__ = ["integer_codes"]
