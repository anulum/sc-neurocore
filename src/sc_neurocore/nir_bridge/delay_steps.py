# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — delays of a connection as whole numbers of steps

"""Read the delay of a connection: one number of steps, or one for each source column."""

from __future__ import annotations

from typing import Any

import numpy as np

from .refusals import NirRefusal


def whole_delay_steps(delay: Any, connection: str) -> int | tuple[int, ...]:
    """Return the delay as ``int``, whichever numbers it was written in.

    Parameters
    ----------
    delay : Any
        A number, or a sequence or array of numbers.
    connection : str
        The name of the connection in the text of a refusal.

    Returns
    -------
    int | tuple[int, ...]
        The steps; a sequence or an array becomes a tuple.

    Raises
    ------
    NirRefusal
        A number is no whole number of steps. A circuit would hold back a spike for a
        shorter time than the network that was written down.
    """
    steps = delay.tolist() if isinstance(delay, np.ndarray) else delay
    if np.ndim(steps) > 0:
        return tuple(_steps(value, connection) for value in steps)
    return _steps(steps, connection)


def _steps(value: Any, connection: str) -> int:
    """Return one number of steps."""
    whole = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if whole or (isinstance(value, (float, np.floating)) and float(value).is_integer()):
        return int(value)
    raise NirRefusal(f"{connection}: delay_steps must be whole numbers of steps, got {value}")
