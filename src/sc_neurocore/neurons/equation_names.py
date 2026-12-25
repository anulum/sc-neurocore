# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Names as an equation reads them

"""Give a name the spelling in which an equation reads it.

An equation is read by Python's grammar, which takes several characters for one letter: the
micro sign of most keyboards (U+00B5) is read as the Greek mu (U+03BC), and the theta symbol
``ϑ`` as ``θ``. A mapping of values keeps the character that was typed, so the equation did
not find the value beside it. A name goes through the same normalisation (NFKC) here.
"""

from __future__ import annotations

from collections.abc import Container, Iterable
from typing import TypeVar
from unicodedata import is_normalized, normalize

from sc_neurocore.neurons.equation_refusals import EquationRefusal

_Value = TypeVar("_Value")


def name_as_read(name: str) -> str:
    """Return the spelling under which an equation reads ``name``.

    Parameters
    ----------
    name : str
        Name of a parameter, a constant or a state variable.

    Returns
    -------
    str
        The name after the normalisation that Python applies to every identifier. A text that
        is no identifier, such as ``x¹``, is returned as it is: no equation can hold it, and the
        normalisation would make the name ``x1`` of it.
    """
    return normalize("NFKC", name) if name.isidentifier() else name


def names_as_read(values: dict[str, _Value], kind: str) -> dict[str, _Value]:
    """Return the values under the names that an equation reads.

    Parameters
    ----------
    values : dict[str, _Value]
        Values by the names that were typed.
    kind : str
        What the names stand for, such as ``"parameter"``; a refusal says it.

    Returns
    -------
    dict[str, _Value]
        ``values`` itself when an equation reads every name as it was typed, else the same
        values in the same order under the names that it reads.

    Raises
    ------
    EquationRefusal
        Two of the names are one name to an equation.
    """
    if all(is_normalized("NFKC", name) for name in values):
        return values
    typed: dict[str, str] = {}
    for name in values:
        first = typed.setdefault(name_as_read(name), name)
        if first != name:
            raise EquationRefusal(
                f"an equation reads the {kind} names {ascii(first)} and {ascii(name)} as one; "
                "rename one of them"
            )
    return {name: values[spelling] for name, spelling in typed.items()}


def require_one_value_per_name(**names: Iterable[str]) -> None:
    """Refuse a name that stands for two values.

    An equation reads one value under a name. The other one would be ignored: a parameter
    ``v`` beside the state ``v``, or a state ``I`` beside the input current.

    Parameters
    ----------
    **names : Iterable[str]
        The names in use, by what they stand for.

    Raises
    ------
    EquationRefusal
        One name is in two of the groups, or a group names the input current ``I``.
    """
    owners = {"I": "input current"}
    for kind, group in names.items():
        for name in group:
            owner = owners.setdefault(name, kind)
            if owner != kind:
                raise EquationRefusal(
                    f"{name!r} is the name of the {owner} and of a {kind}, and an equation "
                    f"reads only one of the two values; rename the {kind}"
                )


def require_states(targets: Iterable[str], state: Container[str]) -> None:
    """Refuse a reset of a name that is no state variable.

    Parameters
    ----------
    targets : Iterable[str]
        The names that the reset assigns.
    state : Container[str]
        The state variables.

    Raises
    ------
    EquationRefusal
        A reset would write a value that nothing integrates and nothing records.
    """
    for name in targets:
        if name not in state:
            raise EquationRefusal(
                f"the reset assigns {name!r}, which is not a state of this neuron"
            )
