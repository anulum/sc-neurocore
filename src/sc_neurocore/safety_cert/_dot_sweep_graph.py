# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Typed graph builder for sweep datapaths

"""Build sweep dot products with explicit SSA values and exact balanced sums."""

from __future__ import annotations

from collections.abc import Sequence


class DotGraph:
    """Append typed operations and render an explicit ordered output interface.

    Parameters
    ----------
    name : str
        Name of the graph.
    """

    def __init__(self, name: str) -> None:
        self._lines = [f"sc.graph @{name} {{"]

    def append(self, expression: str, type_name: str) -> int:
        """Append a typed operation and return its SSA result ID."""
        index = len(self._lines) - 1
        self._lines.append(f"  %{index} = {expression} : {type_name}")
        return index

    def add_tree(self, values: list[int], bits: int) -> int:
        """Sum unsigned products or counts in a balanced tree at their declared total width."""
        while len(values) > 1:
            pairs = [
                self.append(f"sc.word add %{left}, %{right}", f"u{bits}")
                for left, right in zip(values[::2], values[1::2], strict=False)
            ]
            if len(values) % 2:
                pairs.append(values[-1])
            values = pairs
        return values[0]

    def render(self, names: Sequence[str], outputs: Sequence[int]) -> str:
        """Render the graph with one explicit named port for each chosen SSA value."""
        ports = [
            f'  sc.output "{name}" %{value}' for name, value in zip(names, outputs, strict=True)
        ]
        return "\n".join([*self._lines, *ports, "}", ""])
