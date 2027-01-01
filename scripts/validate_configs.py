# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Repository configuration validator

"""Validate the repository configuration files expected by local maintenance.

The script is intentionally small: it checks that the repository root contains
the core project directories and verifies that ``pyproject.toml`` parses as
TOML. It can be executed from the repository root or from the ``scripts``
directory, matching the historical command-line behavior.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path


REQUIRED_PATHS: tuple[str, ...] = (
    "pyproject.toml",
    "src/sc_neurocore",
    "hdl",
    "tests",
    "docs/API_REFERENCE.md",
    "docs/guides/USER_MANUAL.md",
)


def validate_project_structure(root: Path) -> bool:
    """Return whether all required repository paths exist under ``root``.

    Parameters
    ----------
    root : Path
        Repository root to validate.

    Returns
    -------
    bool
        ``True`` when every path in :data:`REQUIRED_PATHS` exists.
    """
    print("Validating Project Structure...")

    all_ok = True
    for relative_path in REQUIRED_PATHS:
        path = root / relative_path
        if path.exists():
            print(f"  [OK] Found {relative_path}")
        else:
            print(f"  [MISSING] {relative_path}")
            all_ok = False

    print(f"Structure Validation: {'PASSED' if all_ok else 'FAILED'}")
    return all_ok


def validate_pyproject(root: Path) -> bool:
    """Return whether ``pyproject.toml`` exists and parses as TOML.

    Parameters
    ----------
    root : Path
        Repository root containing ``pyproject.toml``.

    Returns
    -------
    bool
        ``True`` when the file parses as TOML.
    """
    print("\nValidating pyproject.toml...")
    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.exists():
        print("  [ERROR] pyproject.toml missing")
        return False

    try:
        with pyproject_path.open("rb") as file_obj:
            data = tomllib.load(file_obj)
        project = _mapping_value(data.get("project", {}), "project")
    except Exception as exc:
        print(f"  [ERROR] Parsing failed: {exc}")
        return False

    print(f"  Name: {project.get('name')}")
    print(f"  Version: {project.get('version')}")
    print("pyproject.toml Validation: PASSED")
    return True


def main() -> int:
    """Run repository configuration validation and return a process exit code."""
    root = _resolve_project_root(Path.cwd())
    structure_ok = validate_project_structure(root)
    pyproject_ok = validate_pyproject(root)
    return 0 if structure_ok and pyproject_ok else 1


def _mapping_value(value: object, field_name: str) -> Mapping[str, object]:
    """Return ``value`` as a mapping or raise for malformed TOML structure."""
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"{field_name} must be a table")


def _resolve_project_root(cwd: Path) -> Path:
    """Return the repository root for commands run from root or ``scripts``."""
    if (cwd / "src").exists():
        return cwd
    if cwd.name == "scripts" and (cwd.parent / "src").exists():
        return cwd.parent
    return cwd


if __name__ == "__main__":  # pragma: no cover - subprocess entry point.
    raise SystemExit(main())
