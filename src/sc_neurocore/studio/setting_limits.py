# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio setting limits

"""Validate Studio durations, memory sizes and browser session limits."""

from __future__ import annotations

from typing import Final

#: One hundred Julian years. A date this far from today still exists on the calendar, and a
#: thread can still wait this long; both fail for much larger numbers.
MAX_DURATION_SECONDS: Final = 100 * 365.25 * 86_400

#: The largest signed 64-bit size. Above it lies the number that means no ceiling at all to
#: the operating system, 2**64 - 1, and beyond that one the system call refuses every number.
MAX_ADDRESS_SPACE_BYTES: Final = 2**63 - 1


DEFAULT_STUDIO_BROWSER_MAX_SESSIONS: Final = 1024
DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL: Final = 16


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


def require_browser_session_limits(
    ttl_seconds: float, max_sessions: int, max_sessions_per_principal: int
) -> None:
    """Check the lifetime and both capacities before accepting browser logins.

    Parameters
    ----------
    ttl_seconds : float
        Lifetime of each sign-in in seconds.
    max_sessions : int
        Number of live sessions the process may hold.
    max_sessions_per_principal : int
        Number of live sessions one principal may hold.

    Raises
    ------
    ValueError
        If the lifetime is invalid, either count is not a positive integer
        or the limit for one principal exceeds the process limit.
    """
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (float, int)):
        raise ValueError("Studio browser session TTL must be a number.")
    require_duration(ttl_seconds, "Studio browser session TTL")
    for name, value in (
        ("max_sessions", max_sessions),
        ("max_sessions_per_principal", max_sessions_per_principal),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Studio browser {name} must be a positive integer.")
    if max_sessions_per_principal > max_sessions:
        raise ValueError("Studio browser max_sessions_per_principal cannot exceed max_sessions.")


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
