# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Guidance selected by the caller

"""Check the optional guidance module through the public brain."""

from __future__ import annotations

from pathlib import Path

from tests.gotm_brain_support import observe, reference_texts


def test_gotm_brain_import_detects_local_llm_adapter(tmp_path: Path) -> None:
    """An importable module offers guidance only to a brain with an endpoint."""
    report = observe(reference_texts(tmp_path), "How do I factor a polynomial?")
    assert report["available"] is True
    assert report["active"] is True
    assert report["directives"] == ["FOCUS"]
    assert report["unconfigured"] == "STABILIZE"
