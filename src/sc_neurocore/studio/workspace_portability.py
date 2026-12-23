# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refuse a project value that would not arrive as it is

"""Refuse a project value that would not arrive as it is.

A revision travels as JSON: into its file, into the answer of a route and into an export.
Some values do not survive that. A number such as ``1e400`` is read as infinity and written
as ``null``, so the project opened with an empty field, and an export and its import kept the
loss. Text that is not Unicode, and data nested more deeply than an answer can hold, broke the
answer; a state of that depth was saved and could never be opened again.

A value of this kind is found before anything is handed over, and named by its place.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from sc_neurocore.studio.workspace_schema import WorkspaceSchemaError

#: Deepest level of a value in a revision, which is level 1 itself. The serialiser of the
#: HTTP answers refuses a value one level deeper.
MAX_REVISION_LEVELS = 255
#: Longest place of a value that a refusal quotes.
MAX_QUOTED_PLACE = 120

#: A field name or the index in a list, after the place of the value that holds it.
_Place = tuple["_Place", object] | None


class WorkspaceValueNotPortable(WorkspaceSchemaError):
    """Raised for a value that JSON or an answer cannot carry unchanged.

    Parameters
    ----------
    field : str
        Place of the value, such as ``state.parameters.gain``; shortened when it is long.
    fault : str
        What the place holds, as the object of "holds".

    Attributes
    ----------
    field : str
        The place given at construction.
    """

    field: str

    def __init__(self, field: str, fault: str) -> None:
        super().__init__(
            f"{field} holds {fault}. It would not arrive unchanged, so nothing was opened, "
            "copied or saved."
        )
        self.field = field

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "workspace_value_not_portable",
            "field": self.field,
            "reason": str(self),
        }


def _quoted(place: _Place) -> str:
    """Write the place of a value as text that any answer can carry."""
    parts: list[str] = []
    while place is not None:
        place, key = place
        parts.append(f"[{key}]" if isinstance(key, int) else f".{key}")
    text = "".join(reversed(parts)).removeprefix(".")
    text = text.encode("utf-8", errors="backslashreplace").decode("utf-8")
    return text if len(text) <= MAX_QUOTED_PLACE else text[:MAX_QUOTED_PLACE] + "…"


def _is_unicode(text: str) -> bool:
    """Tell whether a text can be written as UTF-8."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _fault_of(value: Any) -> str | None:
    """Say what keeps a number or a text from arriving as it is."""
    if isinstance(value, float) and not math.isfinite(value):
        return "a number that JSON cannot express"
    if isinstance(value, str) and not _is_unicode(value):
        return "text that is not valid Unicode"
    return None


def require_portable(document: Mapping[str, Any]) -> None:
    """Check that every value of a revision arrives as it is.

    Parameters
    ----------
    document : Mapping[str, Any]
        The revision, or the part of it that is to be checked under its own field names.

    Raises
    ------
    WorkspaceValueNotPortable
        A number is not finite, a text or a field name is not Unicode, or a value lies more
        than :data:`MAX_REVISION_LEVELS` levels deep.
    """
    waiting: list[tuple[_Place, Any, int]] = [(None, document, 1)]
    while waiting:
        place, container, level = waiting.pop()
        named = isinstance(container, Mapping)
        for key, value in container.items() if named else enumerate(container):
            fault = _fault_of(value)
            if level == MAX_REVISION_LEVELS:
                fault = f"data nested more than {MAX_REVISION_LEVELS} levels deep"
            elif isinstance(value, (Mapping, list, tuple)):
                waiting.append(((place, key), value, level + 1))
            if named and isinstance(key, str) and not _is_unicode(key):
                fault = "a field name that is not valid Unicode"
            if fault is not None:
                raise WorkspaceValueNotPortable(_quoted((place, key)), fault)


__all__ = [
    "MAX_QUOTED_PLACE",
    "MAX_REVISION_LEVELS",
    "WorkspaceValueNotPortable",
    "require_portable",
]
