# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the notebook that seals an evidence cart

"""Notebook 43 seals a run as the Studio does, and the reader of the package accepts the seal."""

from __future__ import annotations

from sc_neurocore.studio.evidence_receipt import read_evidence_receipt, subject_of
from sc_neurocore.studio.evidence_seal import seal_sha256
from tests.notebook_support import notebook_cells, run_notebook

NAME = "43_studio_evidence_cart_lab.ipynb"

REPORT = """
import json
print(json.dumps({"entry": entry, "bundle": bundle}))
"""


def test_studio_evidence_cart_lab_declares_pedagogical_boundary() -> None:
    """The text says that the cart is an exercise and no client of the Studio."""
    cells = notebook_cells(NAME)
    text = "\n".join(cell["source"] for cell in cells)

    assert "not a wire-compatible client" in text
    assert "Does not prove" in text
    assert "studio.evidence-cart.v1" in text
    assert all("id" in cell for cell in cells)


def test_studio_evidence_cart_lab_executes_digest_round_trip() -> None:
    """The payload has the digest of its entry, and its receipt is read by the package."""
    outcome = run_notebook(NAME, REPORT)

    entry, bundle = outcome["entry"], outcome["bundle"]
    assert seal_sha256(entry["payload"]) == entry["payload_sha256"]
    assert len(bundle["bundle_sha256"]) == 64
    assert entry["payload"]["spike_count"] > 0

    receipt = read_evidence_receipt(entry["payload"])
    assert receipt is not None
    assert receipt.receipt_id == entry["receipt_id"]
    assert receipt.seal_sha256 == seal_sha256(subject_of(entry["payload"]))
