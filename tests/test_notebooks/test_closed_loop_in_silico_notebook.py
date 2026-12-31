# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the notebook that closes a loop through the spike codec

"""Notebook 47 sends its spikes through the production codec and gets the same ones back."""

from __future__ import annotations

from tests.notebook_support import notebook_cells, run_notebook

NAME = "47_closed_loop_in_silico.ipynb"

REPORT = """
import json
print(json.dumps({
    "exact": codec_round_trip_exact,
    "source": source_raster.tolist(),
    "restored": restored_raster.tolist(),
    "coded_spikes": int(codec_stats.n_spikes),
    "error": float(tracking_mae),
}))
"""


def test_closed_loop_uses_production_codec_without_fallback() -> None:
    """The cells call the codec itself and hide no failure of it."""
    cells = notebook_cells(NAME)
    text = "\n".join(cell["source"] for cell in cells)

    assert "codec.compress(source_raster)" in text
    assert "codec.decompress" in text
    assert "except Exception" not in text
    assert "no fallback" in text
    assert all("id" in cell for cell in cells)


def test_closed_loop_executes_bit_exact_codec_path() -> None:
    """The raster behind the codec is the one before it, and the loop follows its target."""
    outcome = run_notebook(NAME, REPORT)

    assert outcome["exact"] is True
    assert outcome["source"] == outcome["restored"]
    assert outcome["coded_spikes"] == sum(map(sum, outcome["source"])) > 0
    assert outcome["error"] < 0.25
