# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Optional Adapter Contract Tests

"""Contract for optional adapter control paths that run without external services."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from sc_neurocore.formal.lean_bridge import FormalProofEngine


def test_formal_proof_engine_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without Lean or the proof file, the engine reports nothing available and checks nothing."""
    monkeypatch.setattr("sc_neurocore.formal.lean_bridge.shutil.which", lambda _: None)
    engine = FormalProofEngine()
    engine.proof_file = tmp_path / "missing.lean"

    assert engine.is_available() is False
    assert engine.list_axioms() == []
    assert engine.list_theorems() == []
    assert engine.proof_inventory_matches() is False
    assert engine.check_proofs() is False


def test_formal_proof_engine_success_and_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A file matching the reviewed inventories passes; Lean errors and Lean failures do not."""
    proof_file = tmp_path / "safety_bounds.lean"
    proof_file.write_text(
        "\n".join(
            [
                "theorem ok : True := by trivial",
                "  axiom nested_text_is_not_a_declaration : True",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("sc_neurocore.formal.lean_bridge.shutil.which", lambda _: "/usr/bin/lean")
    monkeypatch.setattr("sc_neurocore.formal.lean_bridge.EXPECTED_THEOREMS", ("ok",))
    engine = FormalProofEngine()
    engine.proof_file = proof_file

    assert engine.list_axioms() == []
    assert engine.list_theorems() == ["ok"]
    assert engine.axiom_inventory_matches() is True
    assert engine.theorem_inventory_matches() is True
    assert engine.proof_inventory_matches() is True

    monkeypatch.setattr(
        "sc_neurocore.formal.lean_bridge.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="", stderr=""),
    )
    assert engine.is_available() is True
    assert engine.check_proofs() is True

    monkeypatch.setattr(
        "sc_neurocore.formal.lean_bridge.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="error: bad theorem", stderr=""),
    )
    assert engine.check_proofs() is False

    monkeypatch.setattr(
        "sc_neurocore.formal.lean_bridge.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.CalledProcessError(1, args[0], stderr="native failure")
        ),
    )
    assert engine.check_proofs() is False


def test_formal_proof_engine_rejects_unexpected_axiom(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Any declared axiom fails the empty reviewed allowlist, even when Lean elaborates the file."""
    proof_file = tmp_path / "safety_bounds.lean"
    proof_file.write_text(
        "\n".join(
            [
                "theorem sc_precision_numerator_bound : True := by trivial",
                "axiom sc_add_preserves_range : True",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("sc_neurocore.formal.lean_bridge.shutil.which", lambda _: "/usr/bin/lean")
    monkeypatch.setattr("sc_neurocore.formal.lean_bridge.EXPECTED_THEOREMS", ())
    monkeypatch.setattr(
        "sc_neurocore.formal.lean_bridge.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="", stderr=""),
    )

    engine = FormalProofEngine()
    engine.proof_file = proof_file

    assert engine.axiom_inventory_matches() is False
    assert engine.check_proofs() is False


def test_formal_proof_engine_rejects_theorem_inventory_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing reviewed theorem fails the check, even when Lean elaborates the file."""
    proof_file = tmp_path / "safety_bounds.lean"
    proof_file.write_text(
        "\n".join(
            [
                "theorem retained_contract : True := by trivial",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("sc_neurocore.formal.lean_bridge.shutil.which", lambda _: "/usr/bin/lean")
    monkeypatch.setattr(
        "sc_neurocore.formal.lean_bridge.EXPECTED_THEOREMS",
        ("retained_contract", "missing_contract"),
    )
    monkeypatch.setattr(
        "sc_neurocore.formal.lean_bridge.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="", stderr=""),
    )

    engine = FormalProofEngine()
    engine.proof_file = proof_file

    assert engine.axiom_inventory_matches() is True
    assert engine.theorem_inventory_matches() is False
    assert engine.check_proofs() is False


def test_formal_proof_engine_times_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A Lean run that exceeds its time limit fails the check."""
    proof_file = tmp_path / "safety_bounds.lean"
    proof_file.write_text(
        "\n".join(
            [
                "theorem ok : True := by trivial",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("sc_neurocore.formal.lean_bridge.shutil.which", lambda _: "/usr/bin/lean")
    monkeypatch.setattr(
        "sc_neurocore.formal.lean_bridge.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(args[0], timeout=300)
        ),
    )

    engine = FormalProofEngine()
    engine.proof_file = proof_file

    assert engine.check_proofs() is False
