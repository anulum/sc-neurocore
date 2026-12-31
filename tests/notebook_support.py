# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runs a committed notebook in an interpreter without a display

"""Read a committed notebook, and run its code cells in order as a reader without a display would."""

from __future__ import annotations

import json
from typing import Any

from tests.studio_linked_installation import REPOSITORY, run_in_installation

#: Matplotlib draws into memory, and without a display it shows nothing and says nothing.
_NO_DISPLAY = {"DISPLAY": "", "WAYLAND_DISPLAY": "", "MPLBACKEND": "Agg"}

_RUNNER = """
import json
import sys

path, before, report = sys.argv[1:]
names = {"__name__": "__main__"}
exec(before, names)
with open(path, encoding="utf-8") as notebook:
    cells = json.load(notebook)["cells"]
for index, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"{path}[{index}]", "exec"), names)
exec(report, names)
"""


def notebook_cells(name: str) -> list[dict[str, Any]]:
    """Return the cells of a committed notebook, each with its source as one text."""
    notebook = json.loads((REPOSITORY / "notebooks" / name).read_text(encoding="utf-8"))
    return [{**cell, "source": "".join(cell["source"])} for cell in notebook["cells"]]


def run_notebook(name: str, report: str, *, before: str = "") -> dict[str, Any]:
    """Run a notebook in a child interpreter and return what the report prints.

    Parameters
    ----------
    name : str
        File name below ``notebooks``.
    report : str
        Python source that follows the last cell and sees its names. Its last printed line is
        one JSON object.
    before : str, default=""
        Python source that precedes the first cell.

    Returns
    -------
    dict[str, Any]
        The decoded JSON object.
    """
    path = str(REPOSITORY / "notebooks" / name)
    return run_in_installation(
        REPOSITORY / "src", _RUNNER, path, before, report, environment=_NO_DISPLAY
    )
