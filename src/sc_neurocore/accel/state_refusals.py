# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One error for a computed state that left its range

"""Turn the refusals of a recurrence that got checked arguments into one error for every backend."""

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


__all__ = ["state_refusals"]
