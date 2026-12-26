# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Whole time steps in a duration

"""Count the whole time steps that fit into a duration."""

from __future__ import annotations

import math


def steps_within(duration: float, dt: float) -> int:
    """Count the whole steps that fit into a duration.

    Floats cannot hold most decimal fractions, so a quotient can fall just short of
    the whole number that is meant: ``0.3 / 0.1`` is 2.9999999999999996. A quotient
    within a billionth of a whole number counts as that number.

    Parameters
    ----------
    duration : float
        Length of time, zero or more.
    dt : float
        Length of one step in the same unit, above zero.

    Returns
    -------
    int
        Number of whole steps. It is zero for a duration shorter than one step.

    Raises
    ------
    ValueError
        The step is not above zero, the duration is negative, or one of them is not finite.
    """
    steps = duration / dt if dt > 0 else math.nan
    if not (math.isfinite(steps) and math.isfinite(dt) and steps >= 0):
        raise ValueError(
            f"cannot count steps of {dt} in {duration}: the duration must be a finite number "
            "from zero and the step a finite number above zero"
        )
    nearest = round(steps)
    return nearest if math.isclose(steps, nearest, rel_tol=1e-9) else math.floor(steps)


__all__ = ["steps_within"]
