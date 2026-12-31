# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the notebook that writes a network to NIR and reads it back

"""Notebook 45 takes a small network through a NIR file and runs both to the same output."""

from __future__ import annotations

from tests.notebook_support import notebook_cells, run_notebook

NAME = "45_nir_passport.ipynb"

REPORT = """
import json
print(json.dumps({
    "shape": list(spikes.shape),
    "bytes": int(size),
    "before": a["output"].tolist(),
    "after": b["output"].tolist(),
}))
"""


def test_nir_passport_declares_toy_graph_boundary() -> None:
    """The text calls the network a toy and names what the run does not prove."""
    cells = notebook_cells(NAME)
    text = "\n".join(cell["source"] for cell in cells)

    assert "toy LIF graph" in text
    assert "Does not prove" in text
    assert "nir package required" in text
    assert all("id" in cell for cell in cells)


def test_nir_passport_executes_real_nir_round_trip() -> None:
    """The network that was read back gives the output of the one that was written."""
    outcome = run_notebook(NAME, REPORT)

    assert outcome["shape"] == [80, 5]
    assert outcome["bytes"] > 0
    assert outcome["before"] == outcome["after"]
