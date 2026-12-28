# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio event rule of typed equations

"""When the threshold condition of typed equations counts as a spike.

``level`` counts every step on which the condition holds. That is the rule of a
model whose reset takes the state back below its threshold. ``crossing`` counts a
step on which the condition holds and did not hold on the step before. That is the
rule of a model without a reset, whose state stays above the threshold for many
steps in one spike.

A request, a project or a replay pack that names no rule was written before there
was a choice and means ``level``. The rule is stated in a specification or a
record only where it is not ``level``, so that the digests of those earlier
documents still hold.
"""

from __future__ import annotations

from typing import Literal

from sc_neurocore.refusals import AuthoredRefusal

EventDetection = Literal["level", "crossing"]
DEFAULT_EVENT_DETECTION: EventDetection = "level"


class EventDetectionRefusal(AuthoredRefusal):
    """The event rule of a request cannot be followed for its equations."""


def read_event_detection(value: object, reset: str | None) -> EventDetection:
    """Return the event rule of a request, or say why its equations cannot follow it.

    Parameters
    ----------
    value : object
        The rule as the request states it, or None where it states none.
    reset : str | None
        The reset assignments of the same request.

    Returns
    -------
    EventDetection
        The rule to count by.

    Raises
    ------
    EventDetectionRefusal
        The rule is not known, or crossings are asked for beside a reset.
    EquationRefusal
        The reset cannot be read.
    """
    if value is None or value == "level":
        return "level"
    if value != "crossing":
        raise EventDetectionRefusal(f"{value!r} is no event rule; write level or crossing")
    # The info command loads this module even when NumPy is absent.
    from sc_neurocore.neurons.equation_text import read_reset

    if read_reset(reset):
        raise EventDetectionRefusal(
            "crossing counts the spikes of equations without a reset; "
            "remove the reset, or count by level"
        )
    return "crossing"


def stated_detection(detection: EventDetection) -> dict[str, str]:
    """Return the entry that a specification or a record holds for a rule.

    Parameters
    ----------
    detection : EventDetection
        The rule that is counted by.

    Returns
    -------
    dict[str, str]
        The rule under ``detection``, or nothing for ``level``.
    """
    return {} if detection == DEFAULT_EVENT_DETECTION else {"detection": detection}


__all__ = [
    "DEFAULT_EVENT_DETECTION",
    "EventDetection",
    "EventDetectionRefusal",
    "read_event_detection",
    "stated_detection",
]
