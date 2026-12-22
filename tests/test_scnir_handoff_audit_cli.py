# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR handoff audit command tests

"""The command audits a handoff directory and reports its verdict."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from tests.scnir_handoff_audit_support import write_mixed_handoff


def test_scnir_audit_hdl_cli_writes_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A valid directory gives status zero and the JSON report."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    report_path = tmp_path / "audit.json"

    assert main(["scnir", "audit-hdl", str(handoff), "--output", str(report_path)]) == 0

    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "valid"
    output = capsys.readouterr().out
    assert "SC-NIR HDL handoff valid" in output
    assert "3 stream(s), 3 source module(s)" in output


def test_scnir_audit_hdl_cli_reports_invalid_handoff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory without its manifest gives status one and the reason."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    (handoff / "scnir_source_manifest.json").unlink()

    assert main(["scnir", "audit-hdl", str(handoff)]) == 1

    output = capsys.readouterr().out
    assert "SC-NIR HDL handoff invalid" in output
    assert "missing SC-NIR source manifest" in output
