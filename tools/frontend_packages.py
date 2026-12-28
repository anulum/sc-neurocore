# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed page packages held to their lock

"""Compare the packages under ``studio/frontend/node_modules`` with the lock.

npm writes down what it installed in ``node_modules/.package-lock.json``. The
comparison reads that record and ``package-lock.json``; it does not read the
installed files themselves. ``python -m tools.toolchain_manifest --check-host``
runs it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FRONTEND = "studio/frontend"


class LockFileError(ValueError):
    """An npm lock file cannot be read or names no packages."""


def locked_packages(root: Path, name: str) -> dict[str, Mapping[str, Any]]:
    """Return the packages of an npm lock file by the folder they belong in.

    Parameters
    ----------
    root : Path
        The repository root.
    name : str
        The lock file, relative to the root.

    Returns
    -------
    dict[str, Mapping[str, Any]]
        The entry of each package; the entry of the page itself is left out.

    Raises
    ------
    LockFileError
        If the file cannot be read, is not JSON or holds no table of packages.
    """
    try:
        data = json.loads((root / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LockFileError(f"{name} cannot be read ({type(error).__name__})") from error
    packages = data.get("packages") if isinstance(data, dict) else None
    if not isinstance(packages, dict) or not all(isinstance(p, dict) for p in packages.values()):
        raise LockFileError(f"{name} holds no table of packages")
    return {folder: package for folder, package in packages.items() if folder}


def _difference(wanted: Mapping[str, Any] | None, found: Mapping[str, Any] | None) -> str | None:
    """Return how an installed package differs from the lock, or None when it does not."""
    if wanted is None:
        return "installed, but not in the lock"
    if found is None:
        if wanted.get("optional") or wanted.get("devOptional"):
            return None
        return f"not installed, the lock names {wanted.get('version')}"
    if wanted.get("version") != found.get("version"):
        return f"installed {found.get('version')}, the lock names {wanted.get('version')}"
    if wanted.get("integrity") != found.get("integrity"):
        return "installed from another archive than the lock names"
    return None


def frontend_package_problems(root: Path) -> list[str]:
    """Return every installed page package that differs from the lock.

    An optional package that is not installed is accepted: npm leaves out the
    ones made for other systems.

    Parameters
    ----------
    root : Path
        The repository root.

    Returns
    -------
    list[str]
        One sentence per package that is missing, additional or another one, or
        one sentence when nothing is installed or a file cannot be read. Empty
        when all agree and when the tree holds no page.
    """
    record = f"{FRONTEND}/node_modules/.package-lock.json"
    if not (root / FRONTEND / "package-lock.json").is_file():
        return []
    if not (root / record).is_file():
        return [f"{FRONTEND}: no packages are installed, run `npm ci` there"]
    try:
        locked = locked_packages(root, f"{FRONTEND}/package-lock.json")
        installed = locked_packages(root, record)
    except LockFileError as error:
        return [str(error)]
    differences = {
        folder: _difference(locked.get(folder), installed.get(folder))
        for folder in sorted(locked.keys() | installed.keys())
    }
    return [f"{FRONTEND}/{folder}: {text}" for folder, text in differences.items() if text]
