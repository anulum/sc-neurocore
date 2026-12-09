# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the Lean project, its CI job, its axiom record and the proved statements

"""The Lean proofs are built in CI, keep a complete axiom record and match the package.

``formal/lean/`` is a Lake project whose ``lean-proofs`` job in ``ci.yml`` builds it with
warnings refused and re-checks it with ``leanchecker``. These tests hold the toolchain pin, the
job and the gate to their documented form, require an axiom record for every theorem and axiom
of both libraries, refuse proof shortcuts in the sources, and run the package functions against
the statements the proofs establish.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import yaml

from sc_neurocore._native.core_engine_bridge import sc_multiply, sc_mux, sc_popcount
from sc_neurocore.compiler.function_units import saturate, shift_round

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "formal/lean"
SAFETY_BOUNDS = ROOT / "src/sc_neurocore/formal/proofs/safety_bounds.lean"
AXIOMS = PROJECT / "SCNeuroCore/Axioms.lean"
LEAN_ACTION = "leanprover/lean-action@ba3fdfe5c4476c925da13bf11a005ddb47e47aee"
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
STATED_AXIOMS = {"sc_precision_numerator_bound", "sc_add_preserves_range"}


def _proof_sources() -> list[Path]:
    """Return every Lean source of the two libraries except the axiom record.

    Returns
    -------
    list of Path
        The ``SCNeuroCore`` modules and the safety bounds file.
    """
    modules = sorted(p for p in (PROJECT / "SCNeuroCore").glob("*.lean") if p != AXIOMS)
    return [*modules, SAFETY_BOUNDS]


def _declared(kind: str) -> set[str]:
    """Return the full names of every ``kind`` declaration of the two libraries.

    Parameters
    ----------
    kind : str
        ``theorem`` or ``axiom``.

    Returns
    -------
    set of str
        Names qualified by the module's namespace, when it has one.
    """
    names: set[str] = set()
    for path in _proof_sources():
        text = path.read_text(encoding="utf-8")
        namespace = re.search(r"^namespace (\S+)", text, re.M)
        prefix = f"{namespace.group(1)}." if namespace else ""
        names.update(prefix + name for name in re.findall(rf"^{kind} (\S+)", text, re.M))
    return names


def _records() -> dict[str, set[str]]:
    """Return the axioms each record of ``Axioms.lean`` fixes, by declaration name.

    Returns
    -------
    dict of str to set of str
        Declaration name to the recorded axioms; empty for "does not depend on any axioms".
    """
    records: dict[str, set[str]] = {}
    for name, axioms in re.findall(
        r"/-- info: '([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms) -/",
        AXIOMS.read_text(encoding="utf-8"),
    ):
        records[name] = {a.strip() for a in axioms.split(",") if a.strip()}
    return records


def test_the_toolchain_is_an_exact_lean_release() -> None:
    """The project pins one released Lean version, not a moving channel."""
    pin = (PROJECT / "lean-toolchain").read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"leanprover/lean4:v\d+\.\d+\.\d+", pin), pin


def test_the_ci_job_builds_with_warnings_refused_and_rechecks_and_gates_the_build() -> None:
    """The ``lean-proofs`` job uses the pinned action as documented, and ``build`` needs it."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    job = jobs["lean-proofs"]
    assert job["permissions"] == {"contents": "read"}
    assert job["steps"][0]["uses"].startswith("step-security/harden-runner@")
    lean = [step for step in job["steps"] if str(step.get("uses", "")).startswith("leanprover/")]
    assert [step["uses"] for step in lean] == [LEAN_ACTION]
    settings = lean[0]["with"]
    assert settings["lake-package-directory"] == "formal/lean"
    assert settings["build-args"] == "--wfail"
    assert settings["leanchecker"] is True
    assert "lean-proofs" in jobs["build"]["needs"]


def test_the_build_includes_the_safety_bounds_the_python_engine_checks() -> None:
    """The Lake file builds the package's safety bounds file from where the engine reads it."""
    lakefile = (PROJECT / "lakefile.lean").read_text(encoding="utf-8")
    assert 'srcDir := "../../src/sc_neurocore/formal/proofs"' in lakefile
    assert "roots := #[`safety_bounds]" in lakefile
    assert SAFETY_BOUNDS.is_file()


def test_every_theorem_and_axiom_has_an_axiom_record() -> None:
    """``Axioms.lean`` names every theorem and axiom of both libraries, and nothing else."""
    declared = _declared("theorem") | _declared("axiom")
    assert set(_records()) == declared


def test_proofs_rest_only_on_the_standard_axioms_or_the_two_stated_ones() -> None:
    """Only Lean's standard axioms back the theorems; the two stated axioms back only themselves."""
    records = _records()
    assert _declared("axiom") == STATED_AXIOMS
    for name, axioms in records.items():
        if name in STATED_AXIOMS:
            assert axioms == {name}
        else:
            assert axioms <= STANDARD_AXIOMS, (name, axioms)


def test_the_sources_contain_no_proof_shortcut() -> None:
    """No ``sorry``, ``admit`` or ``native_decide`` appears in a proof source."""
    shortcut = re.compile(r"\b(sorry|admit|native_decide)\b")
    for path in [*_proof_sources(), PROJECT / "SCNeuroCore.lean"]:
        code = re.sub(r"/-.*?-/|--[^\n]*", "", path.read_text(encoding="utf-8"), flags=re.S)
        assert not shortcut.search(code), path


def test_saturate_satisfies_the_proved_statements() -> None:
    """Range, fixed points, idempotence and order hold for widths 1 to 12."""
    for width in range(1, 13):
        high = 2 ** (width - 1) - 1
        low = -high - 1
        values = range(low - 5, high + 6)
        results = [saturate(value, width) for value in values]
        for value, result in zip(values, results):
            assert low <= result <= high
            if low <= value <= high:
                assert result == value
            assert saturate(result, width) == result
        assert results == sorted(results)
    assert (saturate(-(10**9), 16), saturate(10**9, 16)) == (-32768, 32767)


def test_shift_round_satisfies_the_proved_error_bound() -> None:
    """For right shifts of 1 to 6 bits, the error is in (-half step, half step]."""
    for bits in range(1, 7):
        step, half = 2**bits, 2 ** (bits - 1)
        for value in range(-300, 301):
            scaled = shift_round(value, -bits) * step
            assert value - half < scaled <= value + half
        for multiple in range(-20, 21):
            assert shift_round(multiple * step, -bits) == multiple


def test_the_bitstream_kernels_satisfy_the_proved_counts() -> None:
    """Counts stay within 32, AND products within the Fréchet bounds, MUX counts decompose."""
    rng = np.random.default_rng(20261209)
    words = rng.integers(0, 2**32, size=(400, 3), dtype=np.uint64)
    mask = 0xFFFF_FFFF
    for a, b, sel in (tuple(int(x) for x in row) for row in words):
        ones_a, ones_b = sc_popcount(a), sc_popcount(b)
        product = sc_popcount(sc_multiply(a, b))
        assert 0 <= ones_a <= 32 and 0 <= ones_b <= 32
        assert ones_a + ones_b - 32 <= product <= min(ones_a, ones_b)
        selected = sc_popcount(sc_mux(a, b, sel))
        assert selected == sc_popcount(sel & a) + sc_popcount(~sel & mask & b)
