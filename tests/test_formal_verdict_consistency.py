# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Formal verdict consistency

"""Exercise the proof APIs when the launcher fails after a real solver result."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from sc_neurocore.compiler.equivalence_check import prove_equivalence
from sc_neurocore.compiler.formal_property_check import prove_property
from sc_neurocore.nas.equiv import check_equivalence
from tests.equivalence_check_support import _TINY_DUT, _TINY_PORTS, _TINY_REF
from tests.formal_property_check_support import (
    _ACC_RTL,
    _ACC_SVA_WEAK,
    _BAD_RTL,
    _BAD_SVA,
    _CAP_RTL,
    _CAP_SVA,
    _needs_formal,
)


pytestmark = [
    _needs_formal,
    pytest.mark.skipif(os.name != "posix", reason="The failing launcher uses a POSIX shell"),
]


@pytest.fixture
def failed_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return the real solver exit receipt after installing a failing launcher.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: a released SymbiYosys exits with the status its DONE line
    reports, so a verdict followed by a different, failing exit is a faulty or
    replaced launcher. The launcher runs the real solver, records its real exit
    status and only then exits with 23. The real PASS, FAIL and unproven results
    of these designs are in
    ``tests/test_formal_property_check_prove_property_end_to_end.py`` and
    ``tests/test_equivalence_check_equivalence_proof.py``.
    """
    real_sby = shutil.which("sby")
    assert real_sby is not None
    receipt = tmp_path / "solver-exit"
    launcher = tmp_path / "sby"
    launcher.write_text(
        '#!/bin/sh\n"$REAL_SBY" "$@"\necho "$?" > "$SBY_RECEIPT"\nexit 23\n',
        encoding="utf-8",
    )
    launcher.chmod(0o700)
    monkeypatch.setenv("REAL_SBY", real_sby)
    monkeypatch.setenv("SBY_RECEIPT", str(receipt))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    return receipt


def test_nas_rejects_failed_launcher(failed_launcher: Path) -> None:
    """Never certify a LIF neuron after a launcher error."""
    result = check_equivalence(run=True, depth=8, data_width=8, fraction=4)
    assert int(failed_launcher.read_text(encoding="utf-8")) == 0
    assert (result.status, result.passed) == ("ERROR", False)
    assert "returncode=23" in result.log


@pytest.mark.parametrize(
    ("case", "expected_rc"), [("equivalence", 0), ("cap", 0), ("bad", 2), ("acc", 4)]
)
def test_launcher_failure_invalidates_verdict(
    tmp_path: Path, failed_launcher: Path, case: str, expected_rc: int
) -> None:
    """Reject an inconsistent exit even after SBY produced a valid DONE line."""
    work = tmp_path / "proof"
    with pytest.raises(RuntimeError, match=rf"rc={expected_rc}, returncode=23"):
        if case == "equivalence":
            prove_equivalence(
                _TINY_DUT,
                _TINY_REF,
                _TINY_PORTS,
                dut_top="tiny_dut",
                ref_top="tiny_ref",
                depth=10,
                workdir=work,
            )
        elif case == "cap":
            prove_property(_CAP_RTL, _CAP_SVA, top=case, depth=8, workdir=work)
        elif case == "bad":
            prove_property(_BAD_RTL, _BAD_SVA, top=case, depth=8, workdir=work)
        else:
            prove_property(_ACC_RTL, _ACC_SVA_WEAK, top=case, mode="prove", depth=8, workdir=work)
    assert int(failed_launcher.read_text(encoding="utf-8")) == expected_rc
