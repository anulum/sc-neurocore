# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One error for a computed state that left its range

"""Turn the refusals of a recurrence into one error for every backend.

A family of models has one of two contracts. In the first a refused argument is a :class:`ValueError` and a computed
state out of its range a :class:`FloatingPointError`; :func:`state_refusals` gives a backend that does not tell the two
apart this contract. In the second the Python model refuses both with a :class:`ValueError`; :func:`value_refusals`
gives it to the kernels whose shared checks tell the two apart.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def state_refusals() -> Iterator[None]:
    """Raise a refusal of the enclosed recurrence as a :class:`FloatingPointError`.

    Enclose only a call whose arguments were all checked before. The compiled engine and some of the Python models
    refuse a computed value with a :class:`ValueError`, and Python reports a power beyond the range of the numbers
    with an :class:`OverflowError`. After the check of the arguments neither can speak of an argument.

    Yields
    ------
    None
        Nothing; the caller runs the recurrence.

    Raises
    ------
    FloatingPointError
        If the recurrence refuses a value that it computed.
    """
    try:
        yield
    except (ValueError, OverflowError) as error:
        raise FloatingPointError(str(error)) from error


@contextmanager
def value_refusals() -> Iterator[None]:
    """Raise a computed state that a kernel refuses as the :class:`ValueError` of its Python model.

    Enclose the call of a kernel whose model refuses an argument and a computed state alike, not the checks of what
    the kernel returned.

    Yields
    ------
    None
        Nothing; the caller runs the kernel.

    Raises
    ------
    ValueError
        If the kernel refuses a state that it computed.
    """
    try:
        yield
    except FloatingPointError as error:
        raise ValueError(str(error)) from error


__all__ = ["state_refusals", "value_refusals"]
