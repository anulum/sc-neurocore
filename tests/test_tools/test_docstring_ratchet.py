# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The docstring ratchet refuses a new finding and a raised figure

"""Run the docstring ratchet on small repositories with the real linters."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tools import docstring_ratchet as ratchet

ROOT = Path(__file__).resolve().parents[2]
_OPTIONS = '[tool.pydoclint]\nstyle = "numpy"\nskip-checking-short-docstrings = true\n'
_CLEAN = '"""A module."""\n\n\ndef used(value: int) -> int:\n    """Return the value."""\n    return value\n'
_SILENT = "def silent() -> None:\n    return\n"
_WRONG = '''

def wrong(value: int) -> int:
    """Return the value

    Parameters
    ----------
    other : int
        Not the parameter's name.

    Returns
    -------
    int
        The value.
    """
    return value
'''


def _git(root: Path, *arguments: str) -> None:
    """Run a git command in the repository.

    Parameters
    ----------
    root : Path
        The repository.
    *arguments : str
        The command.
    """
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    subprocess.run(["git", *identity, *arguments], cwd=root, check=True, capture_output=True)


def _write(root: Path, name: str, text: str) -> None:
    """Write a file and stage it.

    Parameters
    ----------
    root : Path
        The repository.
    name : str
        Path of the file.
    text : str
        Its content.
    """
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(root, "add", "--", name)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Make a repository whose ledger records one file with two findings.

    Parameters
    ----------
    tmp_path : Path
        Where to make it.

    Returns
    -------
    Path
        The repository, with everything committed.
    """
    (tmp_path / "tools").mkdir()
    _git(tmp_path, "init", "-q")
    _write(tmp_path, "pyproject.toml", _OPTIONS)
    _write(tmp_path, "src/clean.py", _CLEAN)
    _write(tmp_path, "src/old.py", _CLEAN + _WRONG)
    _git(tmp_path, "commit", "-q", "-m", "files")
    assert ratchet.main(["--root", str(tmp_path), "--update"]) == 0
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "ledger")
    return tmp_path


def _run(root: Path, *arguments: str) -> int:
    """Run the ratchet on a repository.

    Parameters
    ----------
    root : Path
        The repository.
    *arguments : str
        Further arguments.

    Returns
    -------
    int
        The exit status.
    """
    return ratchet.main(["--root", str(root), *arguments])


def test_the_ledger_records_the_findings_of_both_linters(repository: Path) -> None:
    """A clean file has no entry, and the recorded state passes."""
    recorded = ratchet.parse_ledger((repository / ratchet.LEDGER).read_text(encoding="utf-8"))
    assert recorded == {"src/old.py": {"D400": 1, "DOC103": 1}}
    assert _run(repository) == 0


@pytest.mark.parametrize(
    ("documented", "body", "rules"),
    [
        (("OSError",), "return path.read_text()", ()),
        (("OSError", "ValueError"), "raise ValueError(path)", ()),
        (("ValueError",), "raise ValueError.from_path(path)", ()),
        (("OSError",), "raise ValueError(path)", ("DOC503",)),
        ((), "raise ValueError(path)", ("DOC501", "DOC503")),
    ],
)
def test_only_an_undocumented_exception_is_a_finding(
    repository: Path, documented: tuple[str, ...], body: str, rules: tuple[str, ...]
) -> None:
    """An exception that a called function raises may be documented, and one raised here must be."""
    entries = "".join(f"    {name}\n        The file is no use.\n" for name in documented)
    raises = f"\n    Raises\n    ------\n{entries}" if documented else ""
    _write(
        repository,
        "src/reader.py",
        '"""A module."""\n\n\ndef read(path: Path) -> str:\n    """Read a file.\n\n'
        "    Parameters\n    ----------\n    path : Path\n        The file.\n\n"
        f'    Returns\n    -------\n    str\n        Its text.\n{raises}    """\n    {body}\n',
    )
    found = ratchet.measure(repository, ["src/reader.py"])
    assert found == ({"src/reader.py": dict.fromkeys(rules, 1)} if rules else {})


def test_a_new_finding_is_refused_in_an_old_and_in_a_new_file(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No file gets one more finding, and ``--update`` does not record it either."""
    _write(repository, "src/old.py", _CLEAN + _WRONG + "\n\n" + _SILENT)
    _write(repository, "tools/new.py", _SILENT)
    assert _run(repository) == 1
    problems = capsys.readouterr().err
    assert "src/old.py: D103 1 findings, 0 allowed" in problems
    assert "tools/new.py: D100 1 findings, 0 allowed" in problems
    before = (repository / ratchet.LEDGER).read_text(encoding="utf-8")
    assert _run(repository, "--update") == 1
    assert "tools/new.py: D103 the figure rose from 0 to 1" in capsys.readouterr().err
    assert (repository / ratchet.LEDGER).read_text(encoding="utf-8") == before


def test_a_repaired_file_has_to_leave_the_ledger(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A lower figure is recorded with the repair, so it cannot rise again."""
    _write(repository, "src/old.py", _CLEAN)
    assert _run(repository, "src/old.py") == 1
    assert "src/old.py: DOC103 below the recorded 1; run --update" in capsys.readouterr().err
    assert _run(repository, "--update") == 0
    assert ratchet.parse_ledger((repository / ratchet.LEDGER).read_text(encoding="utf-8")) == {}


def test_only_the_named_files_are_measured(repository: Path) -> None:
    """The commit hook names the changed files, and an update keeps the figures of the others."""
    _write(repository, "tools/new.py", _SILENT)
    assert _run(repository, "src/old.py", "src/clean.py") == 0
    assert _run(repository, "tools/new.py") == 1
    assert _run(repository, "--update", "src/clean.py") == 0
    assert "src/old.py" in (repository / ratchet.LEDGER).read_text(encoding="utf-8")


def test_a_raised_figure_is_refused_and_a_renamed_file_keeps_its_own(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ledger of the earlier commit decides, so an edited ledger does not help."""
    ledger = repository / ratchet.LEDGER
    _write(repository, "src/clean.py", _CLEAN + "\n\n" + _SILENT)
    text = ledger.read_text(encoding="utf-8") + '"src/clean.py" = { D103 = 1 }\n'
    ledger.write_text(text, encoding="utf-8")
    assert _run(repository) == 1
    assert "src/clean.py: D103 the figure rose from 0 to 1" in capsys.readouterr().err
    _git(repository, "reset", "-q", "--hard")
    _git(repository, "mv", "src/old.py", "src/moved.py")
    assert _run(repository) == 1
    assert _run(repository, "--update") == 0
    recorded = ratchet.parse_ledger(ledger.read_text(encoding="utf-8"))
    assert recorded == {"src/moved.py": {"D400": 1, "DOC103": 1}}


def test_many_files_are_measured_in_parallel(repository: Path) -> None:
    """The figures do not depend on how many files a run reads."""
    for number in range(25):
        _write(repository, f"src/more_{number}.py", _CLEAN)
    assert _run(repository) == 0


@pytest.mark.parametrize(
    ("name", "text", "reason"),
    [
        ("src/clean.py", "def broken(:\n", "ruff exited|invalid syntax"),
        ("pyproject.toml", "[tool.other]\n", "no \\[tool.pydoclint\\] table"),
        (ratchet.LEDGER, "[files\n", "is not TOML"),
        (ratchet.LEDGER, "files = 1\n", "needs a \\[files\\] table"),
        (ratchet.LEDGER, '[files]\n"src/old.py" = { D100 = 0 }\n', "whole number above zero"),
        (ratchet.LEDGER, '[files]\n"src/old.py" = 3\n', "whole number above zero"),
    ],
)
def test_no_verdict_without_a_measurement(
    repository: Path, name: str, text: str, reason: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file, a table or a ledger that cannot be read stops the check with status 2."""
    _write(repository, name, text)
    capsys.readouterr()
    assert _run(repository) == 2
    assert re.match(f"docstring-ratchet: no verdict: .*({reason})", capsys.readouterr().err)


def test_no_verdict_for_a_file_that_is_not_text(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ruff only warns of a file it cannot read, and the check does not take that for a clean one."""
    (repository / "src/clean.py").write_bytes(b"\xff\n")
    capsys.readouterr()
    assert _run(repository) == 2
    assert "Failed to lint src/clean.py" in capsys.readouterr().err


def test_no_verdict_outside_a_repository_or_without_python_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty measurement never reads as clean."""
    assert _run(tmp_path) == 2
    assert "git ls-files failed" in capsys.readouterr().err
    _git(tmp_path, "init", "-q")
    assert _run(tmp_path) == 2
    assert "no tracked Python file under src, tools, scripts" in capsys.readouterr().err


def test_the_module_runs_as_a_program(repository: Path) -> None:
    """The hook and CI call the module, which reports how many files it read."""
    done = subprocess.run(
        [sys.executable, "-m", "tools.docstring_ratchet", "--root", str(repository)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout == "docstring-ratchet: 2 files, 2 findings, none above its figure\n"


def test_the_hook_and_ci_run_the_ratchet_with_one_version_of_pydoclint() -> None:
    """The hook measures the changed files, CI measures all of them against the base commit."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = {hook["id"]: hook for repository in config["repos"] for hook in repository["hooks"]}
    assert hooks["docstring-ratchet"]["entry"] == "python -m tools.docstring_ratchet"
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    runs = "\n".join(str(step.get("run", "")) for step in workflow["jobs"]["lint"]["steps"])
    assert 'python -m tools.docstring_ratchet --base "$BASE"' in runs
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pins = [name for name in project["optional-dependencies"]["dev"] if "pydoclint" in name]
    assert len(pins) == 1
    for lock in ("ci-dev", "lint", "pre-commit"):
        text = (ROOT / f"requirements/{lock}.txt").read_text(encoding="utf-8")
        assert f"{pins[0]} \\\n    --hash=sha256:" in text, lock
