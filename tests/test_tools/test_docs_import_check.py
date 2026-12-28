# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the check of imports in the documentation

"""A documented import is reported when, and only when, the package does not offer the name."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.docs_import_check import main, missing_imports, module_file, module_names

PACKAGE = {
    "__init__.py": "from .core import *\nfrom . import lazy\nVERSION = '1'\n",
    "core.py": "import json as text\nif text:\n    LIMIT = 3\nclass Cell:\n    inner = 1\ndef build():\n    local = 1\n",
    "lazy.py": "NAMES = {'Late': 'core'}\ndef __getattr__(name):\n    return NAMES[name]\n",
    "sub/__init__.py": "from ..core import *\nfrom .leaf import Leaf as Twig\n",
    "sub/leaf.py": "class Leaf: ...\nfor index in range(2): ...\n",
}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Return a source folder with a package of five modules."""
    for name, text in PACKAGE.items():
        path = tmp_path / "src/sc_neurocore" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    return tmp_path / "src"


def example(code: str, fence: str = "python", indent: str = "") -> str:
    """Return a page with one line of text and one example."""
    lines = [f"```{fence}", *code.splitlines(), "```"]
    return "Text\n" + "".join(f"{indent}{line}\n" for line in lines)


def test_a_module_is_a_file_or_a_package(source: Path) -> None:
    """A folder counts through its first file, and an unknown name gives nothing."""
    assert module_file(source, "sc_neurocore.core") == source / "sc_neurocore/core.py"
    assert module_file(source, "sc_neurocore.sub") == source / "sc_neurocore/sub/__init__.py"
    assert module_file(source, "sc_neurocore.absent") is None
    assert module_names(source, "sc_neurocore.absent") == set()


def test_the_names_of_a_module_are_those_a_reader_can_import(source: Path) -> None:
    """Classes, functions, aliases, names in branches and star imports count, inner names do not."""
    core = {"text", "LIMIT", "Cell", "build"}
    assert module_names(source, "sc_neurocore.core") == core
    assert module_names(source, "sc_neurocore") == core | {"lazy", "VERSION"}
    assert module_names(source, "sc_neurocore.sub") == core | {"Twig"}
    assert module_names(source, "sc_neurocore.sub.leaf") == {"Leaf", "index"}


def test_a_module_that_resolves_names_late_offers_those_it_mentions(source: Path) -> None:
    """The names of a lazy module stand in its text only."""
    page = example("from sc_neurocore.lazy import Late, Never\n")
    assert missing_imports(page, source) == ([(3, "sc_neurocore.lazy.Never")], 0)


@pytest.mark.parametrize(
    "code",
    [
        "from sc_neurocore import Cell, core, sub",
        "from sc_neurocore.sub import leaf, Twig",
        "from sc_neurocore.core import *",
        "import sc_neurocore.sub.leaf as leaf, json",
        "import numpy\nfrom numpy import nothing_like_this",
        "from . import neighbour",
        "try:\n    from sc_neurocore import optional_part\nexcept ImportError:\n    pass",
        "if False:\n    import sc_neurocore.absent",
    ],
)
def test_an_import_that_exists_or_may_be_missing_is_accepted(code: str, source: Path) -> None:
    """Other packages and imports that the example guards itself are not the check's matter."""
    assert missing_imports(example(code), source) == ([], 0)


@pytest.mark.parametrize("fence", ["python", "py", 'python title="cell.py"'])
@pytest.mark.parametrize("indent", ["", "    "])
def test_a_missing_name_is_reported_with_its_line(fence: str, indent: str, source: Path) -> None:
    """The line is that of the page, also in an indented example."""
    code = "x = 1\nfrom sc_neurocore.core import (\n    Cell,\n    Gone,\n)\nimport sc_neurocore.absent"
    found = [(4, "sc_neurocore.core.Gone"), (8, "sc_neurocore.absent")]
    assert missing_imports(example(code, fence, indent), source) == (found, 0)


def test_a_module_is_read_once_for_all_pages(source: Path) -> None:
    """The names found for one page serve the next, also those behind a star import."""
    known: dict[str, set[str]] = {}
    assert missing_imports(example("from sc_neurocore import Cell"), source, known) == ([], 0)
    assert known == {
        "sc_neurocore.core": {"text", "LIMIT", "Cell", "build"},
        "sc_neurocore": {"text", "LIMIT", "Cell", "build", "lazy", "VERSION"},
    }
    (source / "sc_neurocore/core.py").unlink()
    gone = example("from sc_neurocore.core import build")
    assert module_names(source, "sc_neurocore.core", known) == known["sc_neurocore.core"]
    assert missing_imports(gone, source, known) == ([(3, "sc_neurocore.core")], 0)


def test_only_python_that_can_be_read_is_checked(source: Path) -> None:
    """Another language is passed over, and a text Python cannot parse is counted."""
    assert missing_imports(example("import sc_neurocore.absent", "bash"), source) == ([], 0)
    assert missing_imports(example("step(current) -> int"), source) == ([], 1)


def test_the_command_reads_the_tracked_pages(
    source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing import fails the command; the changelog tells of the past and is not read."""
    root = source.parent
    (root / "docs").mkdir()
    wrong = example("from sc_neurocore import Gone").encode()
    (root / "docs/page.md").write_bytes(wrong)
    (root / "docs/CHANGELOG.md").write_bytes(wrong)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    assert main(["--root", str(root)]) == 1
    assert "nothing to check" in capsys.readouterr().out
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    assert main(["--root", str(root)]) == 1
    assert capsys.readouterr().out == (
        "docs/page.md:3: sc_neurocore.Gone does not exist\n"
        "1 pages, 1 missing imports, 0 examples not parsed\n"
    )
    (root / "docs/page.md").write_bytes(example("from sc_neurocore import Cell").encode())
    assert main(["--root", str(root)]) == 0
    assert capsys.readouterr().out == "1 pages, 0 missing imports, 0 examples not parsed\n"
