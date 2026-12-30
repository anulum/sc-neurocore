# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal Proof bindings

"""Check the bundled Lean safety bounds with an installed ``lean`` against their reviewed inventories.

Lean takes a theorem without a proof: ``sorry`` is only a warning, and an axiom proves anything. The check therefore
asks Lean, behind the source, on which axioms each reviewed theorem rests.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

#: Axioms of Lean's own core library, on which a proof may rest.
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
EXPECTED_AXIOMS: tuple[str, ...] = ()
EXPECTED_THEOREMS: tuple[str, ...] = (
    "halt_triggered_complete",
    "monitor_soundness",
    "safe_of_halt_false",
    "halt_false_of_safe",
    "unsafe_of_halt_true",
    "halt_true_of_unsafe",
    "safe_transition",
    "safe_transition_halt_deasserted",
    "sc_precision_numerator_bound",
    "sc_add_preserves_range",
    "lif_spike_resets",
    "lif_integrate_clips",
    "lif_spike_branch_bounded",
    "lif_integrate_branch_bounded",
    "lif_threshold_preserved",
    "lif_v_max_preserved",
    "lif_v_reset_preserved",
    "lif_reset_bound_preserved",
    "lif_membrane_bounded",
    "lif_next_membrane_bounded",
    "scc_bounded",
    "scc_left_bounded",
    "scc_right_bounded",
)


_COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.DOTALL)


class FormalProofEngine:
    """Checks the proofs of the bundled ``safety_bounds.lean`` with Lean 4."""

    def __init__(self) -> None:
        self._lean_bin: str | None = shutil.which("lean")
        self.proof_file = Path(__file__).parent / "proofs" / "safety_bounds.lean"

    def is_available(self) -> bool:
        """Return whether ``lean`` is on ``PATH`` and the bundled proof file exists."""
        return self._lean_bin is not None and self.proof_file.exists()

    def _declared(self, keyword: str) -> list[str]:
        """Return the names behind ``keyword`` in the proof file, in their order and without comments.

        ``axiom`` and ``theorem`` are reserved words of Lean, so one outside a comment declares something, whatever
        stands before it: an indentation, ``private`` or an attribute.
        """
        if not self.proof_file.exists():
            return []
        source = _COMMENT.sub(" ", self.proof_file.read_text(encoding="utf-8"))
        return re.findall(rf"(?<![\w.]){keyword}\s+([^\s:({{\[]+)", source)

    def list_axioms(self) -> list[str]:
        """Return the names of the axioms that the proof file declares, also of private ones."""
        return self._declared("axiom")

    def list_theorems(self) -> list[str]:
        """Return the names of the theorems that the proof file declares, in their order."""
        return self._declared("theorem")

    def axiom_inventory_matches(self) -> bool:
        """Return True only when the proof file contains the reviewed axiom set."""
        return tuple(self.list_axioms()) == EXPECTED_AXIOMS

    def theorem_inventory_matches(self) -> bool:
        """Return True only when the proof file contains the reviewed theorem set."""
        return tuple(self.list_theorems()) == EXPECTED_THEOREMS

    def proof_inventory_matches(self) -> bool:
        """Return True only when reviewed theorem and axiom inventories match."""
        return self.theorem_inventory_matches() and self.axiom_inventory_matches()

    def check_proofs(self, timeout: float = 300.0) -> bool:
        """Say whether Lean proves every reviewed theorem from its standard axioms alone.

        Each refusal prints its reason.

        Parameters
        ----------
        timeout : float, default=300.0
            Seconds after which Lean is stopped and the check has failed.

        Returns
        -------
        bool
            ``True`` when the file declares the reviewed theorems and axioms and no others, Lean reports no error, and
            each reviewed theorem rests on :data:`STANDARD_AXIOMS` and the reviewed axioms only. ``False`` in every
            other case, also when Lean is missing, does not start or does not answer for one of the theorems.
        """
        if self._lean_bin is None:
            print("[Formal] Lean 4 unavailable on the system path.")
            return False
        if not self.proof_file.exists():
            print(f"[Formal] The proof file is missing at {self.proof_file}.")
            return False
        if not self.proof_inventory_matches():
            print("[Formal] Proof inventory mismatch.")
            print(f"[Formal] Expected theorems: {list(EXPECTED_THEOREMS)}")
            print(f"[Formal] Found theorems: {self.list_theorems()}")
            print(f"[Formal] Expected axioms: {list(EXPECTED_AXIOMS)}")
            print(f"[Formal] Found axioms: {self.list_axioms()}")
            return False

        print("[Formal] Running formal checking across physical stochastic theorems...")
        source = self.proof_file.read_text(encoding="utf-8") + "\n\n"
        questions = "".join(f"#print axioms {name}\n" for name in EXPECTED_THEOREMS)
        try:
            result = subprocess.run(
                [self._lean_bin, "--stdin", "--json"],
                input=source + questions,
                capture_output=True,
                encoding="utf-8",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print("[Formal] Lean proof check timed out.")
            return False
        except OSError as error:
            print(f"[Formal] Lean did not start: {error}")
            return False
        refusal = _refusal(result, first_question=source.count("\n") + 1)
        if refusal is not None:
            print(f"[Formal] {refusal}")
        return refusal is None


def _refusal(result: subprocess.CompletedProcess[str], first_question: int) -> str | None:
    """Return why the answers of Lean prove less than the reviewed theorems, or ``None``.

    A message counts as an answer only when it stands on the line of its question, so nothing that the proof file
    prints can pass for one.
    """
    messages: list[dict[str, Any]] = [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    ]
    for message in messages:
        if message["severity"] == "error":
            return f"Lean reports an error in line {message['pos']['line']}: {message['data']}"
    if result.returncode != 0:
        return f"Lean ended with {result.returncode}: {(result.stderr or result.stdout).strip()}"
    answers = {message["pos"]["line"]: message["data"] for message in messages}
    for line, theorem in enumerate(EXPECTED_THEOREMS, start=first_question):
        answer = re.fullmatch(
            rf"'{re.escape(theorem)}' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])",
            answers.get(line, ""),
        )
        if answer is None:
            return f"Lean does not say on which axioms {theorem} rests."
        axioms = {name.strip() for name in (answer[1] or "").split(",") if name.strip()}
        foreign = sorted(axioms - STANDARD_AXIOMS - set(EXPECTED_AXIOMS))
        if foreign:
            return f"{theorem} is not proved, it rests on {', '.join(foreign)}."
    return None
