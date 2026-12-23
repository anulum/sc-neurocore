# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — release build recipe tests

"""The release recipe on a small real package: same bytes from different checkouts, and its refusals."""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

from tools.build_release_payload import (
    BUILD_TOOLS,
    PayloadError,
    build_payload,
    main,
    normalise_source_archive,
    require_pinned_tools,
)
from tools.compare_release_payloads import digests

ROOT = Path(__file__).resolve().parents[2]
EPOCH = 1_797_902_000
PINS = "".join(f"{name}=={importlib.metadata.version(name)} \\\n" for name in BUILD_TOOLS)
PROJECT = """[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "sample"
version = "1.0.0"

[tool.setuptools]
packages = ["sample"]
"""


def _git(root: Path, *arguments: str) -> None:
    """Run Git in ``root`` as a fixed author at a fixed time, without the user's configuration."""
    who = {"NAME": "Sample", "EMAIL": "sample@example.invalid", "DATE": f"@{EPOCH} +0000"}
    environment = {
        f"GIT_{role}_{key}": value for role in ("AUTHOR", "COMMITTER") for key, value in who.items()
    }
    subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        env={**os.environ, **environment, "GIT_CONFIG_GLOBAL": os.devnull},
    )


def _checkout(root: Path, pins: str = PINS, project: str = PROJECT) -> Path:
    """Create a repository with one commit of a small package and a built user interface beside it."""
    for name, text in {
        "pyproject.toml": project,
        "requirements/build.txt": pins,
        "sample/__init__.py": '"""Sample."""\n',
        "sample/run.sh": "#!/bin/sh\n",
        "MANIFEST.in": "recursive-include studio/frontend/dist *\n",
        ".gitignore": "dist/\n",
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    (root / "sample/run.sh").chmod(0o755)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "sample")
    (root / "studio/frontend/dist").mkdir(parents=True)
    (root / "studio/frontend/dist/index.html").write_text("<p>ui</p>\n", encoding="utf-8")
    return root


def test_two_checkouts_with_other_modes_and_times_give_the_same_bytes(tmp_path: Path) -> None:
    """Umask, file times, leftovers and uncommitted changes of a checkout do not reach the archives."""
    results = []
    for name, umask in (("first", 0o022), ("second", 0o007)):
        previous = os.umask(umask)
        try:
            root = _checkout(tmp_path / name)
            (tmp_path / f"{name}-work").mkdir()
            if name == "second":
                (root / "sample/__init__.py").write_text("changed = True\n", encoding="utf-8")
                (root / "sample/leftover.py").write_text("", encoding="utf-8")
                os.utime(root / "studio/frontend/dist/index.html", (EPOCH + 9, EPOCH + 9))
            files = build_payload(root, tmp_path / f"{name}-out", tmp_path / f"{name}-work")
            assert os.umask(umask) == umask, "the recipe gives the caller's umask back"
        finally:
            os.umask(previous)
        assert [path.name for path in files] == [
            "sample-1.0.0-py3-none-any.whl",
            "sample-1.0.0.tar.gz",
        ]
        results.append(digests(tmp_path / f"{name}-out"))
    assert results[0] == results[1]
    with zipfile.ZipFile(tmp_path / "second-out/sample-1.0.0-py3-none-any.whl") as wheel:
        assert "sample/leftover.py" not in wheel.namelist()
        assert wheel.read("sample/__init__.py") == b'"""Sample."""\n'
    with tarfile.open(tmp_path / "second-out/sample-1.0.0.tar.gz") as source:
        members = {member.name: member for member in source.getmembers()}
    assert {member.mtime for member in members.values()} == {EPOCH}
    assert {member.uname for member in members.values()} == {""}
    assert {oct(member.mode) for member in members.values()} == {"0o644", "0o755"}
    assert "sample-1.0.0/studio/frontend/dist/index.html" in members, (
        "the built interface is packed"
    )


def test_the_command_builds_and_a_second_run_refuses_the_full_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A payload is never mixed with files of an earlier build. The user interface is optional."""
    root = _checkout(tmp_path / "root")
    shutil.rmtree(root / "studio")
    arguments = ["--root", str(root), "--output", str(tmp_path / "out")]
    assert main(arguments) == 0
    assert capsys.readouterr().out.count("release-payload: wrote") == 2
    assert main(arguments) == 1
    assert "is not empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pins": "build==0.0.1 \\\nsetuptools==0.0.1 \\\n"}, "build 0.0.1 is pinned"),
        ({"project": PROJECT.replace('["sample"]', '["absent"]')}, "the build failed"),
    ],
    ids=["other-tools", "broken-package"],
)
def test_a_build_that_cannot_follow_the_recipe_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], change: dict[str, str], message: str
) -> None:
    """Other tool versions and a failing build end with a message and exit code 1."""
    root = _checkout(tmp_path / "root", **change)
    assert main(["--root", str(root), "--output", str(tmp_path / "out")]) == 1
    assert message in capsys.readouterr().err


def test_a_directory_without_a_commit_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The recipe builds commits only."""
    _git(tmp_path, "init", "-q")
    assert main(["--root", str(tmp_path), "--output", str(tmp_path / "out")]) == 1
    assert "git show failed" in capsys.readouterr().err


def test_every_build_tool_must_be_pinned_and_installed() -> None:
    """A missing pin and a missing tool are both refused."""

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    require_pinned_tools(PINS)
    with pytest.raises(PayloadError, match="pins no build"):
        require_pinned_tools("setuptools==1\n")
    with pytest.raises(PayloadError, match="nothing is installed"):
        require_pinned_tools(PINS, missing)


def test_a_source_archive_with_a_link_is_refused(tmp_path: Path) -> None:
    """The package has no links, so a link in the archive means that something went wrong."""
    archive = tmp_path / "sample.tar.gz"
    with tarfile.open(archive, "w:gz") as target:
        link = tarfile.TarInfo("sample/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/hostname"
        target.addfile(link)
    with pytest.raises(PayloadError, match="sample/link, which is not a file"):
        normalise_source_archive(archive, EPOCH)


def test_the_repository_pins_every_build_tool() -> None:
    """The recipe finds its pins in the file that the release workflows install."""
    text = (ROOT / "requirements/build.txt").read_text(encoding="utf-8")
    assert all(f"\n{name}==" in text for name in BUILD_TOOLS)


def test_the_tool_runs_by_path() -> None:
    """The workflows call the file, not the module."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools/build_release_payload.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0 and "--output" in done.stdout
