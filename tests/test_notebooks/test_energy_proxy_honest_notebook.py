# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the notebook that counts register toggles

"""Notebook 46 counts toggles for every spike it records and does not call them energy."""

from __future__ import annotations

from tests.notebook_support import notebook_cells, run_notebook

NAME = "46_energy_proxy_honest.ipynb"

REPORT = """
import json
print(json.dumps({"rows": [[float(value) for value in row] for row in rows], "registers": REGS_PER_NEURON}))
"""


def test_energy_proxy_declares_toggle_only_boundary() -> None:
    """The text says that toggles are counted and that they are not joules."""
    cells = notebook_cells(NAME)
    text = "\n".join(cell["source"] for cell in cells)

    assert "toggle counts" in text
    assert "not joules" in text
    assert 'backend="python"' in text
    assert all("id" in cell for cell in cells)


def test_energy_proxy_counts_every_recorded_spike() -> None:
    """An event-driven cell toggles its registers once for each spike, below the clocked one."""
    outcome = run_notebook(NAME, REPORT)

    rows, registers = outcome["rows"], outcome["registers"]
    assert rows
    assert all(event == spikes * registers for _, _, event, _, _, spikes in rows)
    assert all(clock > event > 0 for _, clock, event, _, _, _ in rows)
    assert all(rate > 0.0 for _, _, _, _, rate, _ in rows)
