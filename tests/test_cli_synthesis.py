# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — synthesis evidence CLI tests

"""Collect real reports of a placed and routed design through the public command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.cli_test_support import run_cli

REPORTS = Path(__file__).resolve().parent / "fixtures" / "vivado"


def test_collect_synthesis_prints_its_evidence_without_an_output_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The reports of the committed wrapper become one record on standard output."""
    design = tmp_path / "design.json"
    design.write_text(
        json.dumps(
            {
                "mac_count": 128,
                "bitstream_length": 64,
                "decorrelator": "LFSR",
                "mode": "SC",
                "precision_bits": 8,
                "lfsr_polynomial": "x16+x15+x13+x4+1",
            }
        ),
        encoding="utf-8",
    )
    status = run_cli(
        "collect-synthesis",
        "--design",
        str(design),
        "--utilisation",
        str(REPORTS / "system_wrapper_utilization_placed.rpt"),
        "--power",
        str(REPORTS / "system_wrapper_power_routed.rpt"),
        "--accuracy-score",
        "0.99",
        "--latency-cycles",
        "64",
    )
    printed = capsys.readouterr().out
    assert status == 0, printed
    assert "Evidence written" not in printed
    (record,) = json.loads(printed)["observations"]
    assert record["luts_used"] == 1452
    assert record["power_mw"] == pytest.approx(1674.0)
    assert (record["latency_cycles"], record["accuracy_score"]) == (64, 0.99)
