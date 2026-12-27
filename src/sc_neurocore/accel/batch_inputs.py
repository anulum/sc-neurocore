# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — input checks of the models with several traces or a field

"""Checks for a batch of several traces of one length, of events or of one row for each step.

A kernel gets the address of an array and its count and cannot see how long the array is. The
wrappers therefore check every shape before they call it. Nothing is copied before its size is
known to fit.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector


def gate_vector(
    values: npt.ArrayLike, name: str, longest: int | None = None
) -> npt.NDArray[np.float64]:
    """Return the trace of a synaptic gate as one contiguous row.

    A :class:`ValueError` also says that the trace is no row, is too long or holds a value that is
    not finite.

    Parameters
    ----------
    values : npt.ArrayLike
        The trace as the caller gave it; a single number is a trace of one sample.
    name : str
        Name of the argument, for the refusal.
    longest : int | None, default=None
        The largest number of samples that the kernel can count.

    Returns
    -------
    npt.NDArray[np.float64]
        The trace, a copy when the given array is not contiguous or of another type.

    Raises
    ------
    ValueError
        If the trace holds a negative value.
    """
    vector = finite_vector(values, name, longest)
    if (vector < 0.0).any():
        raise ValueError(f"{name} must contain only non-negative values")
    return vector


def event_vector(
    values: npt.ArrayLike, name: str, longest: int | None = None
) -> npt.NDArray[np.int64]:
    """Return a trace of events as one contiguous row of zeros and ones.

    A :class:`ValueError` also says that the trace is no row, is too long or holds a value that is
    not finite.

    Parameters
    ----------
    values : npt.ArrayLike
        The trace as the caller gave it, of numbers or of truth values.
    name : str
        Name of the argument, for the refusal.
    longest : int | None, default=None
        The largest number of samples that the kernel can count.

    Returns
    -------
    npt.NDArray[np.int64]
        The trace as integers.

    Raises
    ------
    ValueError
        If the trace holds another value than zero or one; it is not rounded.
    """
    vector = finite_vector(values, name, longest)
    if not np.isin(vector, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only zero or one")
    return vector.astype(np.int64)


def finite_table(
    values: npt.ArrayLike, name: str, columns: int, longest: int | None = None
) -> npt.NDArray[np.float64]:
    """Return a table with one row for each step as contiguous finite 64-bit numbers.

    Parameters
    ----------
    values : npt.ArrayLike
        The table as the caller gave it.
    name : str
        Name of the argument, for the refusal.
    columns : int
        Number of values in a row.
    longest : int | None, default=None
        The largest number of rows that the kernel can count. A longer table is refused before it
        is copied.

    Returns
    -------
    npt.NDArray[np.float64]
        The table row by row, a copy when the given array is laid out otherwise or of another type.

    Raises
    ------
    ValueError
        If the array has another shape, too many rows or a value that is not finite.
    """
    given = np.asarray(values)
    if given.ndim != 2 or given.shape[1] != columns:
        raise ValueError(f"{name} must have the shape (steps, {columns}): got shape {given.shape}")
    if longest is not None and given.shape[0] > longest:
        raise ValueError(f"{name} length must be at most {longest}: got {given.shape[0]}")
    table = np.ascontiguousarray(given, dtype=np.float64)
    if not np.isfinite(table).all():
        raise ValueError(f"{name} must contain only finite values")
    return table


def require_equal_lengths(
    traces: Mapping[str, npt.NDArray[Any]],
) -> int:
    """Return the number of steps that all traces of a batch have.

    Parameters
    ----------
    traces : Mapping[str, npt.NDArray[Any]]
        The checked traces by the names of their arguments; at least one.

    Returns
    -------
    int
        The common length.

    Raises
    ------
    ValueError
        If a trace is shorter or longer than the first one.
    """
    first, steps = next((name, trace.size) for name, trace in traces.items())
    for name, trace in traces.items():
        if trace.size != steps:
            raise ValueError(
                f"{name} and {first} must be equal-length: got {trace.size} and {steps} values"
            )
    return steps


__all__ = ["event_vector", "finite_table", "gate_vector", "require_equal_lengths"]
