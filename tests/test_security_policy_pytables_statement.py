# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the security policy states who installs and who uses PyTables

"""SECURITY.md and the NeuroML guide say truly how PyTables reaches a user.

Both pages warn that the ``neuroml`` extra installs PyTables, that SC-NeuroCore does not import it
and which setting of PyTables stops the code of a prepared file. Each statement is compared with
its source: the extras in ``pyproject.toml``, the metadata of the installed libNeuroML, a file that
libNeuroML opens and the imports of the package.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from typing import cast

import pytest
from packaging.requirements import Requirement

from tests.shipped_modules_support import shipped_module_paths
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
ADVISORY = "https://osv.dev/vulnerability/GHSA-3r7g-mq96-7hhc"
PAGES = ("SECURITY.md", "docs/guides/neuroml_import.md")


def _extras() -> dict[str, list[str]]:
    """Return the optional dependencies that the package declares."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return cast(dict[str, list[str]], project["optional-dependencies"])


def _imported_packages(path: Path) -> set[str]:
    """Return the first part of every absolute import in one source file."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            names.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.partition(".")[0])
    return names


@pytest.mark.parametrize("page", PAGES)
def test_the_page_names_the_advisory_and_the_affected_reader(page: str) -> None:
    """Each page links the advisory and says which files are dangerous to open."""
    text = " ".join((ROOT / page).read_text(encoding="utf-8").split())
    assert f"[CVE-2026-134019]({ADVISORY})" in text
    assert "HDF5 file from a source that you do not trust" in text


def test_only_the_neuroml_extra_installs_the_library_that_needs_pytables() -> None:
    """No other extra names libNeuroML or PyTables, so the policy names the right one."""
    affected = {
        extra
        for extra, requirements in _extras().items()
        for requirement in requirements
        if Requirement(requirement).name.lower() in {"libneuroml", "tables"}
    }
    assert affected == {"neuroml"}


def test_the_neuroml_extra_requires_a_version_that_can_be_told_not_to_unpickle() -> None:
    """The setting that both pages name came with PyTables 3.12."""
    required = [Requirement(line) for line in _extras()["neuroml"]]
    tables = next(item for item in required if item.name == "tables")
    assert not tables.specifier.contains("3.11.1")
    assert tables.specifier.contains("3.12.0")


@pytest.mark.parametrize("page", PAGES)
def test_the_setting_on_the_page_stops_the_code_of_a_prepared_file(
    page: str, tmp_path: Path
) -> None:
    """The library runs the code of a file as it is installed and leaves it alone with the setting.

    Parameters
    ----------
    page : str
        Page that names the setting.
    tmp_path : Path
        Folder of the prepared file, whose code makes a second folder.
    """
    setting = "tables.parameters.ALLOW_PICKLE = False"
    assert setting in " ".join((ROOT / page).read_text(encoding="utf-8").split())
    program = f"""
import os
import sys
import tables
from neuroml.loaders import NeuroMLHdf5Loader

class MakesAFolder:
    def __reduce__(self):
        return os.mkdir, ("made",)

with tables.open_file("prepared.h5", mode="w") as prepared:
    prepared.create_group("/", "neuroml")
    prepared.root.neuroml._v_attrs.id = MakesAFolder()
if sys.argv[1] == "set":
    {setting}
NeuroMLHdf5Loader.load("prepared.h5")
print("made:", os.path.isdir("made"))
"""
    for choice, outcome in (("set", "made: False"), ("as-installed", "made: True")):
        folder = tmp_path / choice
        folder.mkdir()
        answer = subprocess.run(
            [sys.executable, "-c", program, choice],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=time_limit(60),
            check=False,
        )
        assert answer.returncode == 0, answer.stderr
        assert answer.stdout.splitlines()[-1] == outcome


def test_the_installed_library_requires_pytables() -> None:
    """The metadata of the installed libNeuroML names PyTables as a dependency."""
    required = [Requirement(line) for line in metadata.requires("libNeuroML") or []]
    assert any(item.name == "tables" and "extra" not in str(item.marker) for item in required)


def test_the_package_imports_neither_library() -> None:
    """No module of the package imports PyTables or libNeuroML, as both pages say."""
    sources = shipped_module_paths(ROOT / "src")
    assert sources
    using = [
        str(path.relative_to(ROOT))
        for path in sources
        if _imported_packages(path) & {"tables", "neuroml"}
    ]
    assert using == []


def test_the_installed_version_is_not_newer_than_the_stated_one() -> None:
    """A newer PyTables may hold the repair, and this test then asks for a review of both pages."""
    policy = " ".join((ROOT / "SECURITY.md").read_text(encoding="utf-8").split())
    stated = re.search(r"every published version as affected, up to (\d+)\.(\d+)\.(\d+)", policy)
    assert stated is not None
    installed = re.match(r"(\d+)\.(\d+)\.(\d+)", metadata.version("tables"))
    assert installed is not None
    assert tuple(map(int, installed.groups())) <= tuple(map(int, stated.groups()))
