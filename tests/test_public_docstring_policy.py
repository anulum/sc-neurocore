# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — scoped public docstring policy tests

"""Regression tests for the scoped public docstring policy."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

from tools.docstring_declarations import missing_docstrings, public_definitions
from tools.docstring_policy_scope import FilePolicy
from tools.host_limits import time_limit

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCSTRING_POLICY = REPO_ROOT / "docs" / "docstring_policy.toml"


def test_overload_signatures_are_documented_by_their_implementation() -> None:
    """Overload stubs are skipped; an undocumented implementation is still collected."""
    tree = ast.parse(
        "from typing import overload\n"
        "import typing\n"
        "class G:\n"
        "    @overload\n"
        "    def f(self, x: int) -> int: ...\n"
        "    @typing.overload\n"
        "    def f(self, x: str) -> str: ...\n"
        "    def f(self, x):\n"
        "        return x\n"
    )
    names = [name for name, _ in public_definitions(tree)]
    assert names == ["G", "G.f"]
    (implementation,) = [node for name, node in public_definitions(tree) if name == "G.f"]
    assert ast.get_docstring(implementation) is None


def test_scoped_public_python_files_have_maintained_docstrings() -> None:
    """Policy-listed public Python files must document their public API surface."""
    policy = tomllib.loads(DOCSTRING_POLICY.read_text(encoding="utf-8"))
    min_chars = policy["quality"]["min_docstring_chars"]
    expected_files = policy["quality"]["expected_file_count"]

    violations: list[str] = []
    policy_files = policy["file"]
    assert len(policy_files) == expected_files
    policy_paths = [entry["path"] for entry in policy_files]
    duplicate_paths = sorted({path for path in policy_paths if policy_paths.count(path) > 1})
    assert duplicate_paths == []

    for entry in policy_files:
        path = REPO_ROOT / entry["path"]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        rule = FilePolicy(
            entry.get("require_module_docstring", True), frozenset(entry.get("allow_missing", []))
        )
        violations.extend(
            f"{entry['path']}: {name}" for name in missing_docstrings(tree, rule, min_chars)
        )

    assert violations == []


def test_scoped_public_files_pass_numpy_docstring_rules() -> None:
    """Policy-listed files must satisfy NumPy docstrings and readable-input checks.

    This promotes the scoped policy from a minimum-length floor to enforcing the
    NumPy-convention docstring rules mandated by the 2026-06-17 strict-typing and
    docstring broadcast. The enforced surface is exactly ``docs/docstring_policy.toml``;
    the file list grows package-by-package until ``D`` can be promoted to the global
    ruff ``select``. E902 also rejects unreadable files in this native tool
    invocation instead of accepting a warning from a D-only selector.
    """
    policy = tomllib.loads(DOCSTRING_POLICY.read_text(encoding="utf-8"))
    files = [entry["path"] for entry in policy["file"]]

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--isolated",
            "--config",
            'lint.pydocstyle.convention = "numpy"',
            "--ignore-noqa",
            "--select",
            "D,E902",
            "--no-cache",
            *files,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(600),
    )

    assert completed.returncode == 0, (
        "ruff NumPy-convention docstring violations in policy-scoped files:\n"
        f"{completed.stdout}\n{completed.stderr}"
    )


def test_policy_preserves_trusted_rules_and_enrolls_changed_python() -> None:
    """Require immutable original scope and every changed maintained Python file."""
    completed = subprocess.run(
        [sys.executable, "-m", "tools.docstring_policy_guard", "--repo", str(REPO_ROOT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(1800),
    )
    assert completed.returncode == 0, (
        f"Docstring policy scope or provenance refusal:\n{completed.stdout}\n{completed.stderr}"
    )
