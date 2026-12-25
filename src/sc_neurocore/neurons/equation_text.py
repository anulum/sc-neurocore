# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Equation and reset texts read whole or refused

"""Read equation and reset texts into one expression for each variable.

A text is read whole or refused. A term on a second line, a reset such as ``w += 1`` or a
second equation for the same variable was once left out without a word, and the model that
ran was another one than the model that was written.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sc_neurocore.neurons.equation_refusals import EquationRefusal

_EQUATION = re.compile(r"d(\w+)/dt\s*=\s*(.+)", re.DOTALL)
_ASSIGNMENT = re.compile(r"(\w+)\s*=\s*(.+)", re.DOTALL)


def read_equations(texts: Iterable[str]) -> dict[str, str]:
    """Return the right-hand side of each equation under its variable.

    Parameters
    ----------
    texts : Iterable[str]
        One text ``d<var>/dt = <expr>`` for each state variable.

    Returns
    -------
    dict[str, str]
        The expressions in the order of the texts.

    Raises
    ------
    EquationRefusal
        A text is no equation, or two texts state the change of one variable.
    """
    equations: dict[str, str] = {}
    for text in texts:
        match = _EQUATION.fullmatch(text.strip())
        if match is None:
            raise EquationRefusal(
                f"Cannot parse equation: {text.strip()!r}. Expected 'd<var>/dt = <expr>'"
            )
        name, expression = match.groups()
        if name in equations:
            raise EquationRefusal(f"duplicate equation for {name!r}: write one for each variable")
        equations[name] = expression
    return equations


def read_reset(text: str | None) -> dict[str, str]:
    """Return the right-hand side of each reset assignment under its variable.

    Parameters
    ----------
    text : str | None
        Assignments ``<var> = <expr>`` separated by semicolons; none for ``None``.

    Returns
    -------
    dict[str, str]
        The expressions in the order of the text.

    Raises
    ------
    EquationRefusal
        A part is no assignment, or two parts assign one variable.
    """
    rules: dict[str, str] = {}
    for part in (text or "").split(";"):
        if not part.strip():
            continue
        match = _ASSIGNMENT.fullmatch(part.strip())
        if match is None:
            raise EquationRefusal(
                f"Cannot parse reset: {part.strip()!r}. Expected '<var> = <expr>', "
                "several separated by ';'"
            )
        name, expression = match.groups()
        if name in rules:
            raise EquationRefusal(f"duplicate reset of {name!r}: write one for each variable")
        rules[name] = expression
    return rules
