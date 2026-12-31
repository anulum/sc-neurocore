# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Formal tools found on a search path

"""Ask for the formal tools on search paths that hold all, some or none of them."""

from __future__ import annotations


import pytest

from tests.studio_linked_installation import REPOSITORY, run_in_installation

_PROBE = """
import json, os, sys
from sc_neurocore.compiler.formal_property_check import formal_tools_available
answers = {}
for folder in sys.argv[1:]:
    os.environ["PATH"] = folder
    engines = [name for name in ("z3", "boolector", "yices") if formal_tools_available(name)]
    answers[os.path.basename(folder)] = [formal_tools_available(), engines]
print(json.dumps(answers))
"""


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[object]]:
    """Return the default answer and the usable solvers for each search path.

    The probe asks only whether a program of a name can be found, so the
    programs of these folders are never started.
    """
    root = tmp_path_factory.mktemp("paths")
    paths = {
        "complete": ("sby", "yosys", "z3"),
        "other_solvers": ("sby", "yosys", "boolector", "yices-smt2"),
        "no_solver": ("sby", "yosys", "yices"),
        "no_launcher": ("yosys", "z3", "boolector", "yices-smt2"),
        "no_synthesis": ("sby", "z3", "boolector", "yices-smt2"),
        "empty": (),
    }
    for folder, programs in paths.items():
        (root / folder).mkdir()
        for name in programs:
            (root / folder / name).touch(mode=0o755)
    folders = [str(root / name) for name in paths]
    return run_in_installation(REPOSITORY / "src", _PROBE, *folders)


@pytest.mark.parametrize(
    ("path", "default", "solvers"),
    [
        ("complete", True, ["z3"]),
        ("other_solvers", False, ["boolector", "yices"]),
        ("no_solver", False, []),
        ("no_launcher", False, []),
        ("no_synthesis", False, []),
        ("empty", False, []),
    ],
)
def test_a_proof_needs_the_launcher_the_synthesis_and_its_own_solver(
    answers: dict[str, list[object]], path: str, default: bool, solvers: list[str]
) -> None:
    """Only the solvers that stand beside SymbiYosys and Yosys are usable, Yices under its SMT name."""
    assert answers[path] == [default, solvers]
