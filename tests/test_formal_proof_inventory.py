# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the reviewed inventories of the safety bounds

"""What the proof check reads in the proof file by itself, on a host that needs no Lean.

``formal/lean/tests/test_proof_engine.py`` asks the check on a real Lean.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.formal import FormalProofEngine
from sc_neurocore.formal.lean_bridge import EXPECTED_THEOREMS
from tests.studio_linked_installation import REPOSITORY, run_in_installation

#: Checks the proofs on a host without Lean.
WITHOUT_LEAN = """
import contextlib, io, json
from sc_neurocore.formal import FormalProofEngine
engine = FormalProofEngine()
printed = io.StringIO()
with contextlib.redirect_stdout(printed):
    answer = [engine.is_available(), engine.proof_inventory_matches(), engine.check_proofs()]
print(json.dumps({"answer": answer, "printed": printed.getvalue()}))
"""


def engine_for(folder: Path, source: str) -> FormalProofEngine:
    """Return an engine that finds a program for Lean and reads ``source``."""
    engine = FormalProofEngine()
    engine.proof_file = folder / "safety_bounds.lean"
    engine.proof_file.write_text(source, encoding="utf-8")
    return engine


def test_the_bundled_file_holds_the_reviewed_theorems_and_no_axiom() -> None:
    """The shipped file is the reviewed one."""
    engine = FormalProofEngine()
    assert tuple(engine.list_theorems()) == EXPECTED_THEOREMS
    assert engine.list_axioms() == []
    assert engine.proof_inventory_matches()


def test_without_lean_nothing_is_proved(tmp_path: Path) -> None:
    """The inventory can be read, the proofs cannot be checked."""
    found = run_in_installation(
        REPOSITORY / "src", WITHOUT_LEAN, environment={"PATH": str(tmp_path)}
    )
    assert found["answer"] == [False, True, False]
    assert found["printed"] == "[Formal] Lean 4 unavailable on the system path.\n"


def test_a_missing_file_declares_nothing(tmp_path: Path) -> None:
    """Without its file the engine has nothing to compare."""
    engine = FormalProofEngine()
    engine.proof_file = tmp_path / "missing.lean"
    assert engine.is_available() is False
    assert engine.list_axioms() == engine.list_theorems() == []
    assert engine.proof_inventory_matches() is False


@pytest.mark.parametrize(
    "declaration",
    [
        "axiom cheat : False",
        "  axiom cheat : False",
        "private axiom cheat : False",
        "@[simp] protected axiom cheat: False",
        "open Nat in axiom cheat : False",
        "axiom\n  cheat (n : Nat) : n = 0",
    ],
)
def test_every_form_of_a_declared_axiom_is_found(tmp_path: Path, declaration: str) -> None:
    """Lean takes an axiom in each of these forms, so none of them is overlooked."""
    engine = engine_for(tmp_path, f"theorem fair : True := trivial\n{declaration}\n")
    assert engine.list_axioms() == ["cheat"]
    assert engine.list_theorems() == ["fair"]
    assert engine.axiom_inventory_matches() is False


def test_words_in_comments_declare_nothing(tmp_path: Path) -> None:
    """A comment, a documentation comment and a command that names axioms are no declaration."""
    source = (
        "-- axiom in_a_line : False\n/- theorem in_a_block : True\naxiom too : False -/\n"
        "/-- An axiom here is a word. -/\ntheorem fair : True := trivial\n#print axioms fair\n"
    )
    engine = engine_for(tmp_path, source)
    assert engine.list_axioms() == []
    assert engine.list_theorems() == ["fair"]
