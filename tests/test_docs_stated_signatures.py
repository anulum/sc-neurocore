# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signatures and result fields that the guides state

"""Hold the signatures and the result fields of the compiler references against the code."""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

from sc_neurocore.compiler import intelligence

GUIDES = Path(__file__).resolve().parents[1] / "docs" / "guides"
FULL = (GUIDES / "universal_coverage_api_reference.md").read_text(encoding="utf-8")
SHORT = (GUIDES / "adaptive_reliability_api_reference.md").read_text(encoding="utf-8")
#: Blocks of text that state signatures with their types.
BLOCKS = re.findall(r"^```text\n(def .*?)^```$", FULL, re.M | re.S)
TYPED = re.findall(r"^def (\w+)(\(.*?\) -> [^\n]+)$", "".join(BLOCKS), re.M | re.S)
#: Calls with their defaults, in bold.
CALLS = re.findall(r"^\*\*`(\w+)(\(.*\))`\*\*$", SHORT, re.M)
#: Result classes with the rows of their tables.
RESULTS = re.findall(
    r"^\*\*Returns\*\*: `(?:list\[)?(\w+)\]?`[^\n]*:\n\n\| Field [^\n]*\n[^\n]*\n((?:\|[^\n]*\n)+)",
    FULL,
    re.M,
)


def stated_signature(name: str, rest: str) -> inspect.Signature:
    """Return the signature that Python reads from the text of a page.

    Parameters
    ----------
    name : str
        Name of the function.
    rest : str
        Its parameters, with the type of the result when the page states it.

    Returns
    -------
    inspect.Signature
        The signature, with the types as text.
    """
    names: dict[str, object] = {}
    exec(f"from __future__ import annotations\ndef {name}{rest}: ...", names)
    function = names[name]
    assert callable(function)
    return inspect.signature(function)


def test_the_references_state_what_the_checks_read() -> None:
    """Every signature, call and result of the two references is found."""
    assert (len(TYPED), len(CALLS), len(RESULTS)) == (9, 9, 4)


@pytest.mark.parametrize(("name", "rest"), TYPED)
def test_a_typed_signature_is_the_one_of_the_function(name: str, rest: str) -> None:
    """Names, order, kinds, defaults and types agree.

    Parameters
    ----------
    name : str
        Name of the function.
    rest : str
        Its stated parameters and result.
    """
    assert stated_signature(name, rest) == inspect.signature(getattr(intelligence, name))


@pytest.mark.parametrize(("name", "rest"), CALLS)
def test_a_short_call_has_the_parameters_of_the_function(name: str, rest: str) -> None:
    """Names, order, kinds and defaults agree.

    Parameters
    ----------
    name : str
        Name of the function.
    rest : str
        Its stated parameters.
    """
    stated = stated_signature(name, rest).parameters.values()
    real = inspect.signature(getattr(intelligence, name)).parameters.values()
    assert [(p.name, p.kind, p.default) for p in stated] == [
        (p.name, p.kind, p.default) for p in real
    ]


@pytest.mark.parametrize(("name", "rows"), RESULTS)
def test_a_table_names_every_field_of_the_result(name: str, rows: str) -> None:
    """The table has the fields of the class in their order and with their types.

    Parameters
    ----------
    name : str
        Name of the result class.
    rows : str
        The rows of its table.
    """
    stated = re.findall(r"^\| `(\w+)` \| `([^`]+)` \|", rows, re.M)
    fields = dataclasses.fields(getattr(intelligence, name))
    assert stated == [(field.name, field.type) for field in fields]
