# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the notebook that walks through recorded spikes

"""Notebook 44 reads what is on this host, downloads nothing and stops when it finds nothing."""

from __future__ import annotations

from tests.notebook_support import notebook_cells, run_notebook

NAME = "44_shd_real_spike_walkthrough.ipynb"

REPORT = """
import json
print(json.dumps({
    "recording_found": h5_path is None or h5_path.is_file(),
    "logs": len(logs),
    "chosen": chosen is not None,
}))
"""


def test_shd_walkthrough_declares_local_artifact_boundary() -> None:
    """The text promises no download and says what the walk does not prove."""
    cells = notebook_cells(NAME)
    text = "\n".join(cell["source"] for cell in cells)

    assert "fail closed" in text.lower()
    assert "no network download" in text
    assert "Does not prove" in text
    assert all("id" in cell for cell in cells)


def test_shd_walkthrough_executes_against_committed_data() -> None:
    """The committed logs are found and one of them is chosen."""
    outcome = run_notebook(NAME, REPORT)

    assert outcome["recording_found"] is True
    assert outcome["logs"] > 0
    assert outcome["chosen"] is True
