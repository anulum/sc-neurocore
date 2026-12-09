# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A breaking Python API change is refused outside a major release

"""``tools/python_api_check.py`` picks its release baseline as the engine check does.

Between releases the tagged version of this tree is the baseline and any breaking change fails.
At a release bump the highest lower tag is the baseline and only a major bump admits a breaking
change. A griffe run that did not compare anything never passes.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

import pytest
import yaml

from tools import python_api_check as check

ROOT = Path(__file__).resolve().parents[2]
TAGS = [(4, 2, 0), (4, 3, 0)]
BREAKAGE = "src/sc_neurocore/x.py:12: f(a): Parameter was removed\n"


def test_a_tagged_version_is_its_own_baseline_and_admits_nothing() -> None:
    """Main between releases is compared with the release it carries."""
    assert check.baseline((4, 3, 0), TAGS) == ((4, 3, 0), False)


@pytest.mark.parametrize(
    ("version", "admitted"),
    [((4, 4, 0), False), ((4, 3, 1), False), ((5, 0, 0), True)],
)
def test_a_release_bump_compares_with_the_highest_lower_tag(
    version: tuple[int, int, int], admitted: bool
) -> None:
    """Only a major bump admits a breaking change.

    Parameters
    ----------
    version : tuple of int
        The untagged version of the tree.
    admitted : bool
        Whether a breaking change passes.
    """
    assert check.baseline(version, TAGS) == ((4, 3, 0), admitted)


def test_a_version_below_every_tag_has_no_baseline() -> None:
    """Without a lower release there is nothing to compare with."""
    with pytest.raises(ValueError):
        check.baseline((1, 0, 0), TAGS)


def _repository(tmp_path: Path, version: str) -> Path:
    """Write a minimal pyproject with a given version.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The repository root.
    version : str
        The project version.

    Returns
    -------
    pathlib.Path
        The root.
    """
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nversion = "{version}"\n', encoding="utf-8"
    )
    return tmp_path


def _runner(griffe_code: int, griffe_output: str) -> Any:
    """Return a stand-in for subprocess.run answering git tag and griffe check.

    Parameters
    ----------
    griffe_code : int
        griffe's exit status.
    griffe_output : str
        griffe's output.

    Returns
    -------
    callable
        The stand-in.
    """

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if command[:2] == ["git", "tag"]:
            return subprocess.CompletedProcess(command, 0, "v4.2.0\nv4.3.0\nv-not-a-release\n", "")
        assert command[:2] == ["griffe", "check"] and command[-2:] == ["--against", "v4.3.0"]
        return subprocess.CompletedProcess(command, griffe_code, griffe_output, "")

    return run


@pytest.mark.parametrize(
    ("version", "code", "output", "status"),
    [
        ("4.3.0", 0, "", 0),
        ("4.3.0", 1, BREAKAGE, 1),
        ("4.4.0", 1, BREAKAGE, 1),
        ("5.0.0", 1, BREAKAGE, 0),
        ("5.0.0", 1, "Traceback (most recent call last):\n", 1),
        ("5.0.0", 1, "", 1),
    ],
)
def test_the_check_refuses_what_its_baseline_does_not_admit(
    tmp_path: Path, version: str, code: int, output: str, status: int
) -> None:
    """Compatible passes; a breaking change fails unless a major bump admits it; a crash always fails.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The repository root.
    version : str
        The project version.
    code : int
        griffe's exit status.
    output : str
        griffe's output.
    status : int
        The expected exit status of the check.
    """
    root = _repository(tmp_path, version)
    assert check.main([], run=_runner(code, output), root=root) == status


def test_ci_runs_the_check_with_the_release_tags_and_the_locked_griffe() -> None:
    """The job checks out the full history, installs the hash-locked griffe and runs the check."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    steps = jobs["python-api"]["steps"]
    checkout = next(
        step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert checkout["with"]["fetch-depth"] == 0
    runs = [step.get("run", "") for step in steps]
    assert "python -m pip install --require-hashes -r requirements/griffe.txt" in runs
    assert runs[-1] == "python tools/python_api_check.py"
    lock = (ROOT / "requirements/griffe.txt").read_text(encoding="utf-8")
    assert "griffe==" in lock and "griffecli==" in lock and "--hash=sha256:" in lock
