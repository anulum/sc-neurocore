# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR document CLI tests

"""Exercise SC-NIR document operations through the public CLI."""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

from sc_neurocore.ir import build_scnir_compatibility_audit
from tests.cli_test_support import run_cli
from tests.scnir_handoff_audit_support import write_mixed_handoff

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_scnir_without_action_prints_complete_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A missing action fails closed and advertises every supported workflow."""
    assert run_cli("scnir") == 1
    output = capsys.readouterr().out
    for action in ("validate", "upgrade", "export", "audit-hdl", "compatibility", "closure-audit"):
        assert action in output


@pytest.mark.parametrize(
    ("action", "verdict"),
    [("compatibility", "compatibility matrix"), ("closure-audit", "closure audit")],
)
def test_the_evidence_is_looked_for_in_the_working_directory(
    action: str, verdict: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without a path the working directory is the evidence root.

    This checkout holds the evidence, an empty folder holds none.
    """
    with contextlib.chdir(REPO_ROOT):
        assert run_cli("scnir", action) == 0
    assert f"SC-NIR {verdict} valid: {REPO_ROOT}" in capsys.readouterr().out
    with contextlib.chdir(tmp_path):
        assert run_cli("scnir", action) == 1
    assert f"SC-NIR {verdict} invalid: " in capsys.readouterr().out
    assert not any(tmp_path.iterdir())


def test_scnir_closure_audit_counts_what_it_read(capsys: pytest.CaptureFixture[str]) -> None:
    """The printed summary names the counts of the report, without an output file."""
    report = build_scnir_compatibility_audit(evidence_root=REPO_ROOT)
    assert run_cli("scnir", "closure-audit", str(REPO_ROOT)) == 0
    primitives, files = report["primitive_count"], report["audit_evidence_file_count"]
    assert f"({primitives} primitive(s), {files} evidence file(s))\n" in capsys.readouterr().out


def test_scnir_upgrade_requires_explicit_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Upgrade never overwrites its source document implicitly."""
    source = tmp_path / "source.json"
    source.write_text("{}", encoding="utf-8")

    assert run_cli("scnir", "upgrade", str(source)) == 1
    assert "requires --output" in capsys.readouterr().out


def test_scnir_upgrade_rejects_non_object_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Upgrade rejects JSON arrays before schema migration."""
    source = tmp_path / "source.json"
    source.write_text("[]", encoding="utf-8")

    assert run_cli("scnir", "upgrade", str(source), "--output", str(tmp_path / "out.json")) == 1
    assert "must be a JSON object" in capsys.readouterr().out


def test_scnir_audit_hdl_can_report_without_writing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A valid HDL handoff can be audited as a console-only operation."""
    handoff = write_mixed_handoff(tmp_path / "handoff")
    before = sorted(tmp_path.rglob("*"))

    assert run_cli("scnir", "audit-hdl", str(handoff)) == 0
    assert "3 stream(s), 3 source module(s))\n" in capsys.readouterr().out
    assert sorted(tmp_path.rglob("*")) == before


def test_scnir_export_requires_explicit_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Export never invents or overwrites a destination path."""
    assert run_cli("scnir", "export", str(tmp_path / "model.nir")) == 1
    assert "requires --output" in capsys.readouterr().out


def test_scnir_export_reports_conversion_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model file that is none ends with status one and leaves no document."""
    source, document = tmp_path / "model.nir", tmp_path / "model.scnir.json"
    source.write_text("no HDF5 file", encoding="utf-8")

    assert run_cli("scnir", "export", str(source), "--output", str(document)) == 1
    assert "SC-NIR export failed: " in capsys.readouterr().out
    assert not document.exists()
