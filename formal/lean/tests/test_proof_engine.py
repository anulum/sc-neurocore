# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the proof check with an installed Lean

"""What the check of the safety bounds takes for a proof, asked on a real Lean.

The ``lean-proofs`` job runs this file, because it has Lean; without one the tests fail. Most
cases change the bundled proof file in one place and expect the reason of the refusal.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from sc_neurocore.formal import FormalProofEngine
from tests.studio_linked_installation import REPOSITORY, run_in_installation

BUNDLED = REPOSITORY / "src/sc_neurocore/formal/proofs/safety_bounds.lean"

RUNNING = "[Formal] Running formal checking across physical stochastic theorems...\n"

#: The last line of a theorem's statement; the proof follows it.
STATEMENT = "    (lif_step s input).v_reset = s.v_reset := by\n"

#: Prints an answer for every theorem and then ends the reading of the file.
FORGED = "".join(
    f"#eval IO.println \"'{name}' does not depend on any axioms\"\n"
    for name in FormalProofEngine().list_theorems()
)

#: Checks the proofs in a process of its own, after ``lean`` is gone when a file is named.
CHILD = """
import contextlib, io, json, pathlib, sys
from sc_neurocore.formal import FormalProofEngine
engine = FormalProofEngine()
for name in sys.argv[1:]:
    pathlib.Path(name).unlink()
printed = io.StringIO()
with contextlib.redirect_stdout(printed):
    answer = engine.check_proofs()
print(json.dumps({"answer": answer, "printed": printed.getvalue()}))
"""


def variant(folder: Path, *, proof: str = "", end: str = "") -> FormalProofEngine:
    """Return an engine for the bundled file with a first step in one proof, or with an end."""
    source = BUNDLED.read_text(encoding="utf-8")
    assert source.count(STATEMENT) == 1
    engine = FormalProofEngine()
    engine.proof_file = folder / "safety_bounds.lean"
    engine.proof_file.write_text(
        source.replace(STATEMENT, STATEMENT + proof) + end, encoding="utf-8"
    )
    assert engine.proof_inventory_matches()
    return engine


def refusal(engine: FormalProofEngine, capsys: pytest.CaptureFixture[str]) -> str:
    """Return the reason that the check prints when it refuses the file."""
    assert engine.check_proofs() is False
    told = capsys.readouterr().out
    assert told.startswith(RUNNING + "[Formal] ")
    return told.removeprefix(RUNNING + "[Formal] ")


def test_the_bundled_proofs_are_accepted(capsys: pytest.CaptureFixture[str]) -> None:
    """Lean proves the shipped file, and the check only says that it ran."""
    engine = FormalProofEngine()
    assert engine.is_available()
    assert engine.check_proofs() is True
    assert capsys.readouterr().out == RUNNING


@pytest.mark.parametrize(
    ("proof", "axiom"),
    [
        ("  stop\n", "sorryAx"),
        (
            "  have : 2 + 2 = 4 := by native_decide\n",
            "lif_v_reset_preserved._native.native_decide.ax_1_1",
        ),
    ],
)
def test_a_theorem_without_a_proof_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], proof: str, axiom: str
) -> None:
    """Lean only warns of a proof left out and trusts compiled code; both show in the axioms."""
    told = refusal(variant(tmp_path, proof=proof), capsys)
    assert told == f"lif_v_reset_preserved is not proved, it rests on {axiom}.\n"


def test_an_error_is_told_with_its_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The reason of Lean is passed on."""
    engine = variant(tmp_path, proof="  exact no_such_name\n")
    lines = engine.proof_file.read_text(encoding="utf-8").splitlines()
    told = refusal(engine, capsys)
    assert told.startswith(
        f"Lean reports an error in line {lines.index('  exact no_such_name') + 1}: "
    )
    assert "no_such_name" in told


def test_answers_that_the_file_prints_are_not_taken(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that ends its own reading leaves the questions open, whatever it prints before."""
    told = refusal(variant(tmp_path, end=FORGED + "#exit\n"), capsys)
    assert told == "Lean does not say on which axioms halt_triggered_complete rests.\n"


def test_a_missing_file_and_another_inventory_are_told(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Lean is not asked about a file that is not the reviewed one."""
    engine = variant(tmp_path)
    engine.proof_file.write_text("private axiom cheat : False\n", encoding="utf-8")
    assert engine.check_proofs() is False
    told = capsys.readouterr().out.splitlines()
    assert told[0] == "[Formal] Proof inventory mismatch."
    assert told[2:] == [
        "[Formal] Found theorems: []",
        "[Formal] Expected axioms: []",
        "[Formal] Found axioms: ['cheat']",
    ]
    engine.proof_file.unlink()
    assert engine.is_available() is False
    assert engine.check_proofs() is False
    assert capsys.readouterr().out == (
        f"[Formal] The proof file is missing at {engine.proof_file}.\n"
    )


def test_a_lean_that_takes_too_long_is_stopped(capsys: pytest.CaptureFixture[str]) -> None:
    """The check fails when its time is over."""
    engine = FormalProofEngine()
    assert engine.check_proofs(timeout=0.001) is False  # expires: Lean needs longer to start
    assert capsys.readouterr().out == RUNNING + "[Formal] Lean proof check timed out.\n"


def test_a_lean_that_does_not_run_is_told(tmp_path: Path) -> None:
    """One that is gone by now, and one whose toolchain is not installed, both have a reason."""
    installed = shutil.which("lean")
    assert installed is not None, "these tests need Lean: install elan"
    lean = tmp_path / "lean"
    lean.symlink_to(installed)
    source = REPOSITORY / "src"
    gone = run_in_installation(source, CHILD, str(lean), environment={"PATH": str(tmp_path)})
    assert gone["answer"] is False
    assert (
        f"[Formal] Lean did not start: [Errno 2] No such file or directory: '{lean}'"
        in (gone["printed"])
    )
    other = run_in_installation(
        source, CHILD, environment={"ELAN_TOOLCHAIN": str(tmp_path / "no_toolchain")}
    )
    assert other["answer"] is False
    assert other["printed"].startswith(RUNNING + "[Formal] Lean ended with 1: ")
    assert "no_toolchain" in other["printed"]
