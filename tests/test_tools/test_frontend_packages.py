# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the comparison of installed page packages with their lock

"""The comparison names each package that differs and accepts what npm leaves out."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tools.frontend_packages import (
    FRONTEND,
    LockFileError,
    frontend_package_problems,
    locked_packages,
)

ROOT = Path(__file__).resolve().parents[2]
LOCK = f"{FRONTEND}/package-lock.json"
RECORD = f"{FRONTEND}/node_modules/.package-lock.json"


@pytest.fixture
def page(tmp_path: Path) -> Path:
    """Return a tree with the repository's lock and a record of every required package.

    Parameters
    ----------
    tmp_path : Path
        Fresh directory of the test.

    Returns
    -------
    Path
        The tree's root.
    """
    (tmp_path / RECORD).parent.mkdir(parents=True)
    shutil.copy2(ROOT / LOCK, tmp_path / LOCK)
    lock = json.loads((ROOT / LOCK).read_text(encoding="utf-8"))["packages"]
    packages = {
        folder: package
        for folder, package in lock.items()
        if folder and not (package.get("optional") or package.get("devOptional"))
    }
    write_record(tmp_path, packages)
    return tmp_path


def write_record(root: Path, packages: dict[str, Any]) -> None:
    """Write what npm would note as installed.

    Parameters
    ----------
    root : Path
        The tree's root.
    packages : dict
        The entries by their folder.
    """
    (root / RECORD).write_text(json.dumps({"packages": packages}), encoding="utf-8")


def test_an_installation_of_the_lock_agrees(page: Path) -> None:
    """Both kinds of optional packages may be missing, and the page itself is no package.

    Parameters
    ----------
    page : Path
        A tree whose record holds every required package.
    """
    lock = json.loads((page / LOCK).read_text(encoding="utf-8"))["packages"]
    assert "" in lock
    for kind in ("optional", "devOptional"):
        assert any(entry.get(kind) for entry in lock.values())
    assert frontend_package_problems(page) == []


def test_each_difference_is_named_by_its_folder(page: Path) -> None:
    """A package can be missing, additional, of another version or from another archive.

    Parameters
    ----------
    page : Path
        A tree whose record holds every required package.
    """
    locked = locked_packages(page, LOCK)
    packages: dict[str, Any] = dict(locked_packages(page, RECORD))
    react, vite = locked["node_modules/react"], locked["node_modules/vite"]
    typescript = locked["node_modules/typescript"]
    del packages["node_modules/react"]
    packages["node_modules/vite"] = {**vite, "version": "0.0.1"}
    packages["node_modules/typescript"] = {**typescript, "integrity": "sha512-AAAA"}
    packages["node_modules/a-stranger"] = {"version": "1.0.0"}
    write_record(page, packages)
    assert frontend_package_problems(page) == [
        f"{FRONTEND}/node_modules/a-stranger: installed, but not in the lock",
        f"{FRONTEND}/node_modules/react: not installed, the lock names {react['version']}",
        f"{FRONTEND}/node_modules/typescript: installed from another archive than the lock names",
        f"{FRONTEND}/node_modules/vite: installed 0.0.1, the lock names {vite['version']}",
    ]


def test_a_page_without_installed_packages_is_named(page: Path) -> None:
    """A checkout in which npm never ran gets one sentence, a tree without a page none.

    Parameters
    ----------
    page : Path
        A tree whose record is taken away.
    """
    (page / RECORD).unlink()
    assert frontend_package_problems(page) == [
        f"{FRONTEND}: no packages are installed, run `npm ci` there"
    ]
    (page / LOCK).unlink()
    assert frontend_package_problems(page) == []


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"\xff\xfe\x00", "cannot be read (UnicodeDecodeError)"),
        (b"{", "cannot be read (JSONDecodeError)"),
        (b"[]", "holds no table of packages"),
        (b'{"packages": []}', "holds no table of packages"),
        (b'{"packages": {"node_modules/x": 1}}', "holds no table of packages"),
    ],
)
@pytest.mark.parametrize("name", [LOCK, RECORD])
def test_a_damaged_file_is_one_named_problem(
    page: Path, name: str, content: bytes, reason: str
) -> None:
    """No damaged lock and no damaged record ends in a traceback or passes.

    Parameters
    ----------
    page : Path
        A tree with a lock and a record.
    name : str
        The file that is damaged.
    content : bytes
        What it holds instead.
    reason : str
        End of the sentence.
    """
    (page / name).write_bytes(content)
    with pytest.raises(LockFileError):
        locked_packages(page, name)
    assert frontend_package_problems(page) == [f"{name} {reason}"]


def test_the_host_check_of_a_tree_names_its_page_packages(page: Path) -> None:
    """The command asks for the page packages beside the tools.

    Parameters
    ----------
    page : Path
        A tree whose record holds a package that the lock does not name.
    """
    write_record(page, {**locked_packages(page, RECORD), "node_modules/a-stranger": {}})
    ended = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nfrom pathlib import Path\n"
            "from tools.toolchain_manifest import MANIFEST, check_host, load_manifest\n"
            "manifest = load_manifest(Path(MANIFEST))\n"
            "print(*check_host(Path(sys.argv[1]), manifest, path=''), sep='\\n')",
            str(page),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ended.returncode == 0, ended.stderr
    assert (
        f"{FRONTEND}/node_modules/a-stranger: installed, but not in the lock"
        in ended.stdout.splitlines()
    )
