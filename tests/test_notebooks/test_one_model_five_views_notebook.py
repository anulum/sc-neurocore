# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the notebook that looks at three catalogue models

"""Notebook 41 runs three models of the catalogue and says what its views do not prove."""

from __future__ import annotations

from tests.notebook_support import notebook_cells, run_notebook

NAME = "41_one_model_five_views.ipynb"

REPORT = """
import json
print(json.dumps({"models": sorted(MODELS), "distance": float(mse), "last_error": float(errs[-1])}))
"""


def test_one_model_five_views_has_honest_boundary_and_clean_schema() -> None:
    """The committed notebook has unique cells without outputs and names its models."""
    cells = notebook_cells(NAME)
    text = "\n".join(cell["source"] for cell in cells)
    ids = [cell["id"] for cell in cells]

    assert len(ids) == len(set(ids))
    assert "does not prove" in text.lower()
    assert "HodgkinHuxleyNeuron" in text
    assert "MorrisLecarNeuron" in text
    assert "AdExNeuron" in text
    assert all(cell.get("outputs", []) == [] for cell in cells)


def test_one_model_five_views_executes_catalogue_models() -> None:
    """The three models run, and the error of the longest stream is below one percent."""
    outcome = run_notebook(NAME, REPORT)

    assert outcome["models"] == ["AdExNeuron", "HodgkinHuxleyNeuron", "MorrisLecarNeuron"]
    assert outcome["distance"] > 0.0
    assert outcome["last_error"] < 0.01
