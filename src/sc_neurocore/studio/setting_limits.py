# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio setting limits

"""Bounds a Studio duration or memory setting must keep to be usable once it is accepted."""

from __future__ import annotations

from typing import Final

#: One hundred Julian years. A date this far from today still exists on the calendar, and a
#: thread can still wait this long; both fail for much larger numbers.
MAX_DURATION_SECONDS: Final = 100 * 365.25 * 86_400

#: The largest signed 64-bit size. Above it lies the number that means no ceiling at all to
#: the operating system, 2**64 - 1, and beyond that one the system call refuses every number.
MAX_ADDRESS_SPACE_BYTES: Final = 2**63 - 1


def require_duration(seconds: float, name: str) -> None:
    """Refuse a duration that no clock, thread or process limit can hold.

    Parameters
    ----------
    seconds : float
        The configured duration.
    name : str
        The setting's name, as the refusal should state it.

    Raises
    ------
    ValueError
        If the duration is not a number, not positive or longer than 100 years.
    """
    # A NaN compares false with everything, so the range is asked for, not its opposite.
    if not 0 < seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"{name} must be positive and at most 100 years.")


def require_address_space(size_bytes: int, name: str) -> None:
    """Refuse an address-space ceiling outside the range of a signed 64-bit size.

    Parameters
    ----------
    size_bytes : int
        The configured ceiling.
    name : str
        The setting's name, as the refusal should state it.

    Raises
    ------
    ValueError
        If the ceiling is not positive or needs more than 63 bits.
    """
    if not 0 < size_bytes <= MAX_ADDRESS_SPACE_BYTES:
        raise ValueError(f"{name} must be positive and at most {MAX_ADDRESS_SPACE_BYTES} bytes.")
