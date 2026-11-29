# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Honesty and evidence-grounding tests for PQC, compliance, and SBOM helpers

"""Verify that compiler intelligence security/compliance helpers never emit fabricated claims.

Tests run directly against the real functions and real temporary directories
without monkeypatching.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import sc_neurocore
from sc_neurocore.compiler.intelligence import (
    format_compliance_report,
    generate_compliance_matrix,
    generate_sbom,
    protect_ip_pqc,
)


def test_pqc_helper_never_claims_quantum_safety_or_cryptographic_signature() -> None:
    """The helper discloses that only an unauthenticated SHA3-256 content digest is computed."""
    result = protect_ip_pqc("sc_lif", {"v": "-(v)/tau + I"})

    assert result.quantum_safe is False
    assert result.cryptographic_signature is False
    assert result.signature_hex == ""
    assert result.key_size_bits == 0
    assert result.algorithm == "SHA3-256-digest-only"
    assert result.requested_algorithm == "CRYSTALS-Dilithium"
    assert result.security_level == 3
    assert len(result.digest_hex) == 64
    assert all(ch in "0123456789abcdef" for ch in result.digest_hex)
    assert "not implemented" in result.notice.lower()


def test_pqc_digest_covers_equation_values_not_keys_only() -> None:
    """Changing an equation expression changes the content digest deterministically."""
    first = protect_ip_pqc("sc_lif", {"v": "-(v)/tau + I"})
    same = protect_ip_pqc("sc_lif", {"v": "-(v)/tau + I"})
    mutated = protect_ip_pqc("sc_lif", {"v": "0.0 * v + malicious_override"})
    level5 = protect_ip_pqc("sc_lif", {"v": "-(v)/tau + I"}, security_level=5)

    assert first.digest_hex == same.digest_hex
    assert first.digest_hex != mutated.digest_hex
    assert first.digest_hex != level5.digest_hex


def test_pqc_helper_fails_closed_when_cryptographic_pqc_is_required() -> None:
    """Requesting a real cryptographic PQC signature raises NotImplementedError."""
    with pytest.raises(NotImplementedError, match="FIPS 204|ML-DSA"):
        protect_ip_pqc("sc_lif", {"v": "a"}, require_pqc=True)


@pytest.mark.parametrize("bad_level", [0, 1, 4, 6])
def test_pqc_helper_refuses_unknown_security_level(bad_level: int) -> None:
    """Unsupported NIST security levels are refused explicitly.

    Parameters
    ----------
    bad_level : int
        An unsupported NIST security level outside ``{2, 3, 5}``.
    """
    with pytest.raises(ValueError, match="security_level"):
        protect_ip_pqc("sc_lif", {"v": "a"}, security_level=bad_level)


def test_compliance_matrix_defaults_to_all_gaps_without_evidence() -> None:
    """No DO-254, IEC 61508, or ISO 26262 item is marked covered or partial by default."""
    entries = generate_compliance_matrix("sc_lif")

    assert len(entries) == 9
    assert all(entry.status == "gap" for entry in entries)
    assert not any(entry.status in {"covered", "partial"} for entry in entries)


def test_compliance_matrix_verifies_real_non_empty_files_when_artefact_dir_given(
    tmp_path: Path,
) -> None:
    """When artefact_dir is provided, coverage requires non-empty regular files on disk.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory holding real artefact fixtures.
    """
    missing_dir_entries = generate_compliance_matrix(
        "sc_lif",
        has_compilation_summary=True,
        has_comparison_report=True,
        has_tmr=True,
        has_checksum=True,
        has_sva=True,
        has_provenance=True,
        artefact_dir=tmp_path,
    )
    assert all(entry.status == "gap" for entry in missing_dir_entries)

    # Zero-byte placeholder files must not count as evidence.
    (tmp_path / "sc_lif_tmr.v").write_text("", encoding="utf-8")
    empty_entries = generate_compliance_matrix(
        "sc_lif",
        has_tmr=True,
        artefact_dir=tmp_path,
    )
    by_id = {entry.req_id: entry for entry in empty_entries}
    assert by_id["DO254-3"].status == "gap"
    assert by_id["IEC61508-2"].status == "gap"
    assert by_id["ISO26262-2"].status == "gap"

    # Real non-empty TMR file covers TMR-only rows and yields partial for TMR+checksum.
    (tmp_path / "sc_lif_tmr.v").write_text("module sc_lif_tmr; endmodule\n", encoding="utf-8")
    partial_entries = generate_compliance_matrix(
        "sc_lif",
        has_tmr=True,
        has_checksum=True,
        artefact_dir=tmp_path,
    )
    by_id = {entry.req_id: entry for entry in partial_entries}
    assert by_id["DO254-3"].status == "covered"
    assert by_id["DO254-5"].status == "gap"
    assert by_id["IEC61508-2"].status == "partial"
    assert by_id["ISO26262-2"].status == "covered"

    # Adding checksum promotes IEC61508-2 and DO254-5 to covered.
    (tmp_path / "sc_lif_checksum.v").write_text(
        "module sc_lif_checksum; endmodule\n", encoding="utf-8"
    )
    both_entries = generate_compliance_matrix(
        "sc_lif",
        has_tmr=True,
        has_checksum=True,
        artefact_dir=tmp_path,
    )
    by_id = {entry.req_id: entry for entry in both_entries}
    assert by_id["DO254-5"].status == "covered"
    assert by_id["IEC61508-2"].status == "covered"

    # Writing all remaining artefacts yields full verified coverage.
    for filename in (
        "sc_lif_compilation_summary.md",
        "sc_lif_provenance.json",
        "sc_lif_sva.sv",
        "sc_lif_comparison.md",
    ):
        (tmp_path / filename).write_text("evidence\n", encoding="utf-8")
    full_entries = generate_compliance_matrix(
        "sc_lif",
        has_compilation_summary=True,
        has_comparison_report=True,
        has_tmr=True,
        has_checksum=True,
        has_sva=True,
        has_provenance=True,
        artefact_dir=tmp_path,
    )
    assert all(entry.status == "covered" for entry in full_entries)


def test_compliance_matrix_refuses_unknown_standard_and_report_discloses_scope() -> None:
    """Unknown standards raise ValueError, single-standard filters work, and reports disclose scope."""
    with pytest.raises(ValueError, match="Unsupported compliance standard"):
        generate_compliance_matrix("sc_lif", standards=["DO-254", "UNKNOWN-9999"])

    assert {e.standard for e in generate_compliance_matrix("sc_lif", standards=["DO-254"])} == {
        "DO-254"
    }
    assert {e.standard for e in generate_compliance_matrix("sc_lif", standards=["IEC 61508"])} == {
        "IEC 61508"
    }
    assert {e.standard for e in generate_compliance_matrix("sc_lif", standards=["ISO 26262"])} == {
        "ISO 26262"
    }

    entries = generate_compliance_matrix("sc_lif")
    report = format_compliance_report(entries)
    assert "self-assessed" in report.lower()
    assert "not a formal" in report.lower()


def test_sbom_uses_live_package_version_and_discloses_inventory_scope() -> None:
    """SBOM reports the live sc_neurocore version instead of hardcoded 3.15.7 and discloses status."""
    sbom = generate_sbom("sc_lif", "artix7", dependencies={"numpy": "2.0.0"})

    root_component = sbom.components[0]
    assert root_component["name"] == "sc-neurocore"
    assert root_component["version"] == sc_neurocore.__version__
    assert root_component["version"] != "3.15.7"
    assert sbom.spec_compliant is False
    assert sbom.schema_status == "summary_inventory_not_regulatory_sbom"
    assert "not a schema-validated" in sbom.notice.lower()

    spdx = generate_sbom("sc_lif", "artix7", sbom_format="SPDX")
    assert spdx.format == "SPDX"
    assert spdx.spec_compliant is False


def test_sbom_refuses_unknown_format() -> None:
    """Unsupported SBOM format names are refused explicitly."""
    with pytest.raises(ValueError, match="sbom_format"):
        generate_sbom("sc_lif", "artix7", sbom_format="CUSTOM")
