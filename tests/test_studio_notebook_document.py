# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stable cell identity for generated Studio notebooks

"""Generated notebooks preserve all cells, including identical source text."""

import re

from sc_neurocore.studio.notebook_document import code_cell, markdown_cell, python_notebook


def test_identical_cells_keep_separate_deterministic_ids() -> None:
    """Give repeated cells separate valid IDs without changing the source cells."""
    cells = [markdown_cell("Repeated text"), markdown_cell("Repeated text"), code_cell("x = 1")]
    document = python_notebook(cells, {"experiment": "example"})
    assert (document["nbformat"], document["nbformat_minor"]) == (4, 5)
    ids = [cell["id"] for cell in document["cells"]]
    assert len(set(ids)) == len(cells)
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cell_id) for cell_id in ids)
    assert [
        {key: value for key, value in cell.items() if key != "id"} for cell in document["cells"]
    ] == cells
    assert document == python_notebook(cells, {"experiment": "example"})
