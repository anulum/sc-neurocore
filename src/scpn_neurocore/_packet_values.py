# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Ownership of nested packet evidence

"""Detach mutable packet fields without invoking application copy hooks."""

from __future__ import annotations

from typing import Any


def snapshot(value: Any) -> Any:
    """Copy JSON containers while retaining tuples and repeated references.

    Parameters
    ----------
    value : Any
        A packet field containing scalars and nested dictionaries or sequences.

    Returns
    -------
    Any
        A detached value with the original container layout.

    Raises
    ------
    RecursionError
        The value is circular or exceeds the interpreter's nesting limit.
    """
    completed: dict[int, Any] = {}

    def visit(item: Any) -> Any:
        """Reuse only completed subtrees so cycles cannot enter a packet."""
        if not isinstance(item, (dict, list, tuple)):
            return item
        key = id(item)
        if key not in completed:
            if isinstance(item, dict):
                completed[key] = {name: visit(child) for name, child in item.items()}
            else:
                children = [visit(child) for child in item]
                completed[key] = tuple(children) if isinstance(item, tuple) else children
        return completed[key]

    return visit(value)
