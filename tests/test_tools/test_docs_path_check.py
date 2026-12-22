# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the check of file paths in the documentation

"""A file name on a page is reported when, and only when, Git holds no such file."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tools.docs_path_check import accepted_names, main, missing_paths

HELD = frozenset(
    {
        "docs/guides/start.md",
        "docs/benchmarks/speed.md",
        "docs/guides/examples/first.py",
        "studio/frontend/src/App.test.tsx",
        "tests/test_cell_reset.py",
        "tests/test_cell_step.py",
        "tools/check.py",
    }
)


@pytest.mark.parametrize(
    "name",
    [
        "tools/check.py",
        "tests/test_cell_reset.py::TestReset::test_all",
        "tests/test_cell_*.py",
        "benchmarks/speed.md",
        "examples/first.py",
        "src/App.test.tsx",
    ],
)
def test_a_held_file_is_found_from_every_place(name: str) -> None:
    """The root, the page's folder, ``docs`` and the frontend are places a name can start from."""
    assert missing_paths("docs/guides/start.md", f"Run `{name}`.\n", HELD) == []


@pytest.mark.parametrize(
    "name", ["tools/gone.py", "tests/test_net_*.py", "docs/speed.md", "engine/src/lib.rs"]
)
def test_a_missing_file_is_reported_with_its_line(name: str) -> None:
    """The line counts from one, and the name is given as the page writes it."""
    text = f"# Title\n\nSee `tools/check.py` and\n`{name}`.\n"
    assert missing_paths("docs/guides/start.md", text, HELD) == [(4, name)]


@pytest.mark.parametrize(
    "text",
    [
        "https://example.org/tools/gone.py",
        "/home/user/tools/gone.py",
        "other-tools/gone.py",
        "tools/gone.pyc",
        "tools/gone",
        "library/gone.py",
    ],
)
def test_text_that_names_no_file_of_the_repository_is_left_alone(text: str) -> None:
    """A web address, an absolute path, another folder and an unknown type are not checked."""
    assert missing_paths("README.md", f"{text}\n", HELD) == []


def test_every_mention_is_reported_in_reading_order() -> None:
    """Two names on one line and a name written twice give one entry each time."""
    text = "tools/a.py tools/b.py\ntools/a.py\n"
    assert missing_paths("README.md", text, HELD) == [
        (1, "tools/a.py"),
        (1, "tools/b.py"),
        (2, "tools/a.py"),
    ]


def test_an_accepted_name_needs_a_reason(tmp_path: Path) -> None:
    """The reasons are read by name, a missing list is empty, and an entry without one is refused."""
    source = tmp_path / "accepted.toml"
    assert accepted_names(source) == {}
    source.write_bytes(b'[[name]]\npath = "tests/test_yours.py"\nreason = " You write it. "\n')
    assert accepted_names(source) == {"tests/test_yours.py": "You write it."}
    source.write_bytes(b'[[name]]\npath = "b.py"\n[[name]]\npath = "a.py"\nreason = " "\n')
    with pytest.raises(ValueError, match=r"^no reason is given for a\.py, b\.py$"):
        accepted_names(source)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Return a repository with one page, one tool and the names of a changelog and of a report."""
    files = {
        "README.md": "Run `tools/check.py`.\n",
        "tools/check.py": "",
        "CHANGELOG.md": "Removed `tools/old.py`.\n",
        "docs/reports/2026.md": "Read `tools/old.py`.\n",
        "docs/research/study.md": "Read `tools/old.py`.\n",
        "docs/archive/page.md": "Read `tools/old.py`.\n",
        "results/run/notes.md": "Read `tools/old.py`.\n",
        "docs/development/RELEASE_NOTES_v1.md": "Read `tools/old.py`.\n",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    subprocess.run(["git", "init", "-q", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    return tmp_path


def test_a_repository_in_order_passes(repository: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Pages that describe one day are not read, and the summary counts the rest."""
    assert main(["--root", str(repository)]) == 0
    assert capsys.readouterr().out == "1 pages, 0 missing files, 0 accepted names\n"


def test_a_missing_file_fails_the_check(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file on the disk that Git does not hold is missing for every other reader."""
    (repository / "tools/new.py").write_bytes(b"")
    (repository / "README.md").write_bytes(b"\nRun `tools/new.py`.\n")
    assert main(["--root", str(repository)]) == 1
    assert capsys.readouterr().out == (
        "README.md:2: tools/new.py does not exist\n1 pages, 1 missing files, 0 accepted names\n"
    )


def test_an_accepted_name_passes_until_no_page_needs_it(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The entry is counted once however often it is used, and fails when its last use is gone."""
    accepted = repository / "docs/docs_path_exceptions.toml"
    accepted.write_bytes(b'[[name]]\npath = "tests/test_yours.py"\nreason = "You write it."\n')
    page = repository / "README.md"
    page.write_bytes(b"Write `tests/test_yours.py`.\nRun `tests/test_yours.py`.\n")
    assert main(["--root", str(repository)]) == 0
    assert capsys.readouterr().out == "1 pages, 0 missing files, 1 accepted names\n"
    page.write_bytes(b"Nothing is named.\n")
    assert main(["--root", str(repository)]) == 1
    assert capsys.readouterr().out == (
        "docs/docs_path_exceptions.toml: tests/test_yours.py is not needed\n"
        "1 pages, 0 missing files, 0 accepted names\n"
    )


def test_a_repository_without_pages_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty search is no proof that every name is right."""
    subprocess.run(["git", "init", "-q", "."], cwd=tmp_path, check=True)
    assert main(["--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out == "No Markdown page is tracked: nothing to check.\n"


def test_the_documentation_of_this_repository_names_only_files_that_exist() -> None:
    """The command as the commit hook runs it passes on the committed pages."""
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [sys.executable, "-m", "tools.docs_path_check"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stderr) == (0, ""), done.stdout
