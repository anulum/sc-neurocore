# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the user manual names real commands and is reviewed with every release

"""Hold the version and the commands of the user manual to the package."""

from __future__ import annotations

import ast
import builtins
import re
from pathlib import Path

import pytest

import sc_neurocore
from sc_neurocore.cli import main
from tests.shipped_modules_support import shipped_module_paths

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/guides/USER_MANUAL.md"
TEXT = PAGE.read_text(encoding="utf-8")
COMMANDS = sorted(set(re.findall(r"\bsc-neurocore ([a-z]+(?:-[a-z]+)*)", TEXT)))


def test_the_manual_was_reviewed_for_this_version() -> None:
    """A release changes the version, and this test then asks for a new review of the page."""
    assert f"**Reviewed for version {sc_neurocore.__version__}.**" in TEXT


def test_every_class_named_in_the_text_exists() -> None:
    """A name in capitals and small letters is a class of the package or of Python itself."""
    prose = re.sub(r"(?ms)^```.*?^```$", "", TEXT)
    named = set(re.findall(r"`([A-Z]+[a-z]\w*|[A-Z]{3,})`", prose))
    assert {"BitstreamEncoder", "StochasticLIFNeuron"} <= named
    modules = shipped_module_paths(ROOT / "src")
    trees = (ast.parse(path.read_text(encoding="utf-8")) for path in modules)
    classes = {node.name for tree in trees for node in tree.body if isinstance(node, ast.ClassDef)}
    assert named - classes - set(dir(builtins)) == set()


def test_the_manual_names_the_main_commands() -> None:
    """The search for commands finds those of the hardware path and of Studio."""
    assert {"info", "hardware-path", "studio"} <= set(COMMANDS)


@pytest.mark.parametrize("command", COMMANDS)
def test_a_command_of_the_manual_exists(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    """The command line knows the command and prints its help."""
    with pytest.raises(SystemExit) as leaving:
        main([command, "--help"])
    assert leaving.value.code == 0
    assert f"usage: sc-neurocore {command}" in capsys.readouterr().out
