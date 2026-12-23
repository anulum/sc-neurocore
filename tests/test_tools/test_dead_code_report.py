# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The dead-code report lists unused names and never fails on them

"""Run the report on small repositories and hold its CI job, lock and review page together."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tools import dead_code_report

ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = '''\
"""A package with one used and one unused function."""


def used(value: int, ignored: int) -> int:
    """Return the value."""
    return value


def unused() -> int:
    """Return zero."""
    return 0
'''


def _repository(root: Path, files: dict[str, str]) -> Path:
    """Make a repository with one commit that holds the files.

    Parameters
    ----------
    root : Path
        Where to make it.
    files : dict of str to str
        Path and text of each file.

    Returns
    -------
    Path
        The repository.
    """
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for command in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-q", "-m", "files"]):
        subprocess.run(["git", *command], cwd=root, check=True)
    return root


def test_the_report_lists_only_names_of_the_package_that_nothing_uses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A use in the tests counts, and unused names outside the package are not reported."""
    root = _repository(
        tmp_path / "repository",
        {
            "src/package.py": _PACKAGE,
            "tests/test_package.py": "from package import used\n\nassert used(1, 2) == 1\n",
            "tools/helper.py": "def nobody_calls_this() -> None:\n    return\n",
        },
    )
    report = tmp_path / "reports" / "first"
    assert dead_code_report.main([str(report), "--root", str(root)]) == 0
    assert (report / "findings.txt").read_text("utf-8") == (
        "src/package.py:4: unused variable 'ignored' (100% confidence)\n"
        "src/package.py:9: unused function 'unused' (60% confidence)\n"
    )
    text = (report / "summary.md").read_text("utf-8")
    assert capsys.readouterr().out == text
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, encoding="utf-8", check=True
    )
    assert f"at `{head.stdout.strip()}`" in text
    assert "2 candidates for review." in text
    assert "| unused function | 1 |\n| unused variable | 1 |\n" in text
    assert text.endswith("- `src/package.py:4` unused variable 'ignored'\n")


def test_a_package_without_unused_names_gives_an_empty_report(tmp_path: Path) -> None:
    """Nothing to review is a report as well, without the list of certain findings."""
    root = _repository(tmp_path / "repository", {"src/package.py": "print(1)\n"})
    report = tmp_path / "report"
    assert dead_code_report.main([str(report), "--root", str(root)]) == 0
    assert (report / "findings.txt").read_text("utf-8") == ""
    text = (report / "summary.md").read_text("utf-8")
    assert "0 candidates for review." in text
    assert "Certain" not in text


def test_a_scan_that_cannot_read_a_file_leaves_no_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file with a syntax error stops the command instead of shortening the list."""
    root = _repository(tmp_path / "repository", {"src/package.py": "def broken(:\n"})
    report = tmp_path / "report"
    assert dead_code_report.main([str(report), "--root", str(root)]) == 2
    assert "Vulture ended with" in capsys.readouterr().err
    assert not report.exists()


def test_a_directory_without_a_commit_or_an_existing_report_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A report names the commit it read, and it never overwrites another one."""
    root = tmp_path / "repository"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    assert dead_code_report.main([str(tmp_path / "report"), "--root", str(root)]) == 2
    assert "no commit to report on" in capsys.readouterr().err
    _repository(root, {"src/package.py": "print(1)\n"})
    taken = tmp_path / "taken"
    taken.mkdir()
    assert dead_code_report.main([str(taken), "--root", str(root)]) == 2
    assert "taken" in capsys.readouterr().err


def test_a_line_that_is_no_finding_is_refused() -> None:
    """A changed output format stops the report instead of dropping lines."""
    with pytest.raises(dead_code_report.ReportError, match="unexpected line"):
        dead_code_report.parse("src/a.py:1: unused import 'x' (90% confidence)\nsomething else\n")


def test_the_command_runs_as_a_script(tmp_path: Path) -> None:
    """The file works as the program CI calls."""
    root = _repository(tmp_path / "repository", {"src/package.py": _PACKAGE})
    script = ROOT / "tools" / "dead_code_report.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "report"), "--root", str(root)],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert (result.returncode, result.stderr) == (0, "")
    assert "3 candidates for review." in result.stdout


def test_ci_keeps_the_report_and_one_version_of_vulture_is_pinned() -> None:
    """The job installs the hash-locked scanner, keeps the report, and no other gate waits on it."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/change-review.yml").read_text("utf-8"))
    steps = workflow["jobs"]["dead-code-report"]["steps"]
    runs = "\n".join(step.get("run", "") for step in steps)
    assert "python -m pip install --require-hashes -r requirements/vulture.txt" in runs
    assert 'python tools/dead_code_report.py "$RUNNER_TEMP/dead-code-report"' in runs
    upload = steps[-1]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["if-no-files-found"] == "error"
    source = (ROOT / "requirements/vulture.in").read_text("utf-8")
    pinned = re.search(r"^vulture==\S+$", source, re.MULTILINE)
    assert pinned is not None
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    assert pinned[0] in project["project"]["optional-dependencies"]["dev"]
    lock = (ROOT / "requirements/vulture.txt").read_text("utf-8")
    assert f"{pinned[0]} \\\n    --hash=sha256:" in lock
