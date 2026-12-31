# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Equivalence proof without its tools

"""Refuse an equivalence proof where the formal tools are not on the search path."""

from __future__ import annotations

from pathlib import Path

from tests.studio_linked_installation import REPOSITORY, run_in_installation

_REFUSED = """
import json, sys
from pathlib import Path
from sc_neurocore.compiler.equivalence_check import prove_equivalence
from tests.equivalence_check_support import _TINY_DUT, _TINY_PORTS, _TINY_REF
work = Path(sys.argv[1])
refusals = []
for options in ({}, {"engine": "boolector"}, {"abc_bmc": True}):
    try:
        prove_equivalence(
            _TINY_DUT, _TINY_REF, _TINY_PORTS, dut_top="tiny_dut", ref_top="tiny_ref", workdir=work, **options
        )
    except RuntimeError as error:
        refusals.append(str(error))
print(json.dumps({"refusals": refusals, "written": work.exists()}))
"""


def test_a_proof_without_its_tools_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    """The refusal names the three programs that the chosen engine needs."""
    empty = tmp_path / "empty"
    empty.mkdir()
    answer = run_in_installation(
        REPOSITORY / "src", _REFUSED, str(tmp_path / "work"), environment={"PATH": str(empty)}
    )
    assert answer == {
        "refusals": [
            f"SymbiYosys ('sby'), Yosys ('yosys') and the '{program}' {kind} must be on PATH"
            for program, kind in (
                ("z3", "SMT solver"),
                ("boolector", "SMT solver"),
                ("yosys-abc", "solver"),
            )
        ],
        "written": False,
    }
