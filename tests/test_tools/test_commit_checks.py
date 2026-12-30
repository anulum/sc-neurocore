# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pre-commit checks on real Git candidates

"""Exercise public documentation and binding checks on staged Python sources."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest
import yaml

from tests.docstring_policy_guard_support import (
    DOCUMENTED_SOURCE,
    REPO_ROOT,
    fixture_git,
    repository_fixture,
    run_guard,
    write_policy,
)
from tests.engine_gate_inventory import GUARDED_BINDING_FILES
from tools.docstring_policy_guard import check_scope
from tools.host_limits import time_limit


def test_only_the_staged_public_declarations_count(tmp_path: Path) -> None:
    """Ignore private and nested definitions but check async declarations and overload bodies."""
    root = repository_fixture(tmp_path)
    source = root / "original.py"
    source.write_text(
        '"""Too short."""\n'
        "from typing import overload\n"
        "import typing\n"
        "class _Internal:\n"
        "    def read(self): return 1\n"
        "class Bank:\n"
        "    def _value(self): return 1\n"
        "    async def read(self): return self._value()\n"
        "@overload\n"
        "def convert(value: int) -> int: ...\n"
        "@typing.overload\n"
        "def convert(value: str) -> str: ...\n"
        "def convert(value):\n"
        '    """Short."""\n'
        "    def inner(): return value\n"
        "    return inner()\n"
        "async def load(): return 0\n",
        encoding="utf-8",
    )
    fixture_git(root, "add", "original.py")
    source.write_text(DOCUMENTED_SOURCE, encoding="utf-8")
    assert check_scope(root, {}).violations == (
        "original.py: module docstring",
        "original.py: Bank",
        "original.py: Bank.read",
        "original.py: convert",
        "original.py: load",
    )
    refused = run_guard(root)
    assert refused.returncode == 1 and "original.py: Bank.read" in refused.stderr
    fixture_git(root, "add", "original.py")
    assert run_guard(root).returncode == 0


def test_numpy_style_uses_the_same_staged_bytes_as_the_length_check(tmp_path: Path) -> None:
    """An unstaged edit cannot add or remove a style finding from the candidate."""
    root = repository_fixture(tmp_path)
    source = root / "original.py"
    bad = (
        DOCUMENTED_SOURCE
        + 'def sample():\n    """Return the current sample value"""\n    return 0\n'
    )
    good = bad.replace('value"""', 'value."""')
    source.write_text(bad, encoding="utf-8")
    fixture_git(root, "add", "original.py")
    source.write_text(good, encoding="utf-8")
    result = run_guard(root)
    assert result.returncode == 1
    assert "original.py:3" in result.stderr and "D400" in result.stderr
    fixture_git(root, "add", "original.py")
    source.write_text(bad, encoding="utf-8")
    assert run_guard(root).returncode == 0


def test_documentation_check_fails_when_ruff_is_unavailable(tmp_path: Path) -> None:
    """A clean interpreter without Ruff must not attest a documented source."""
    root = repository_fixture(tmp_path)
    (root / "original.py").write_text(DOCUMENTED_SOURCE + "VALUE = 1\n", encoding="utf-8")
    fixture_git(root, "add", "original.py")
    environment = tmp_path / "interpreter"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(environment)],
        check=True,
        timeout=time_limit(600),
    )
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # The event of a hosted run belongs to another checkout than the one made here.
    local = {key: value for key, value in os.environ.items() if not key.startswith("GITHUB_")}
    result = subprocess.run(
        [str(python), "-B", "-m", "tools.docstring_policy_guard", "--repo", str(root)],
        cwd=REPO_ROOT,
        env={**local, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
    )
    assert result.returncode == 2
    assert "Could not check original.py with Ruff" in result.stderr
    assert "No module named ruff" in result.stderr
    assert not result.stdout


def test_new_policy_rows_and_stronger_rules_check_unchanged_sources(tmp_path: Path) -> None:
    """Enrolling an existing file or raising its minimum checks the committed source."""
    root = repository_fixture(tmp_path)
    (root / "legacy.py").write_text(
        DOCUMENTED_SOURCE + "def export(): return 1\n", encoding="utf-8"
    )
    fixture_git(root, "add", "legacy.py")
    fixture_git(root, "commit", "-m", "Existing file outside the documentation policy")
    write_policy(root, ["original.py", "legacy.py"])
    fixture_git(root, "add", "docs/docstring_policy.toml")
    result = check_scope(root, {})
    assert result.changed_files == 0
    assert result.violations == ("legacy.py: export",)
    write_policy(root, ["original.py"], minimum=60)
    fixture_git(root, "add", "docs/docstring_policy.toml")
    assert check_scope(root, {}).violations == ("original.py: module docstring",)


def test_prior_exceptions_apply_only_to_the_reviewed_declarations(tmp_path: Path) -> None:
    """Honour an existing exception while reporting new debt in the same class."""
    root = repository_fixture(tmp_path)
    policy = write_policy(root, ["original.py"])
    policy.write_text(
        policy.read_text(encoding="utf-8")
        + 'require_module_docstring = false\nallow_missing = ["Bank.old"]\n',
        encoding="utf-8",
    )
    fixture_git(root, "add", "docs/docstring_policy.toml")
    fixture_git(root, "commit", "-m", "Established exception for the old method")
    (root / "original.py").write_text(
        'class Bank:\n    """Collect readings from the bank."""\n'
        "    def old(self): return 1\n    def new(self): return 2\n",
        encoding="utf-8",
    )
    fixture_git(root, "add", "original.py")
    assert check_scope(root, {}).violations == ("original.py: Bank.new",)


@pytest.mark.parametrize("source", [b"def incomplete(", b"\xff"])
def test_unreadable_declarations_identify_the_staged_path(tmp_path: Path, source: bytes) -> None:
    """Refuse a parse failure or invalid UTF-8 without reporting a successful check."""
    root = repository_fixture(tmp_path)
    (root / "original.py").write_bytes(source)
    fixture_git(root, "add", "original.py")
    result = run_guard(root)
    assert result.returncode == 2
    assert "original.py" in result.stderr and "Traceback" not in result.stderr


def _engine_check(root: Path) -> subprocess.CompletedProcess[str]:
    """Run the registered command on the test repository, including for deletion-only commits."""
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = (
        item
        for repo in config["repos"]
        for item in repo["hooks"]
        if item["id"] == "engine-gate-inventory"
    )
    assert hook["always_run"] is True and hook["pass_filenames"] is False
    interpreter, *args = shlex.split(hook["entry"])
    assert interpreter == "python"
    return subprocess.run(
        [sys.executable, "-B", *args],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=time_limit(180),
    )


def test_binding_inventory_follows_staged_renames_deletions_and_calls(tmp_path: Path) -> None:
    """Check the actual binding sources and inventory across additions, removals and repairs."""
    root = repository_fixture(tmp_path)
    for name in GUARDED_BINDING_FILES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, target)
    (root / "tests/test_optional.py").write_text(
        'import pytest\npytest.importorskip("sc_neurocore_engine")\n'
        "from sys import getrecursionlimit as require_engine\nrequire_engine()\n",
        encoding="utf-8",
    )
    (root / "tests/test_plain.py").write_text("VALUE = 1\n", encoding="utf-8")
    fixture_git(root, "add", "tests")
    fixture_git(root, "commit", "-m", "Reviewed binding tests")
    original = "tests/test_equation_map_time_step.py"
    moved = "tests/equivalence/test_step.py"
    shutil.copyfile(root / original, root / moved)
    assert _engine_check(root).returncode == 0
    fixture_git(root, "add", moved)
    addition = _engine_check(root)
    assert addition.returncode == 1 and moved in addition.stderr
    fixture_git(root, "rm", original)
    rename = _engine_check(root)
    assert rename.returncode == 1 and original in rename.stderr and moved in rename.stderr
    for name in ("__init__.py", "engine_gate_inventory.py", "engine_gate_provenance.py"):
        shutil.copyfile(REPO_ROOT / "tests" / name, root / "tests" / name)
    inventory = root / "tests/engine_gate_inventory.py"
    text = inventory.read_text(encoding="utf-8").replace(original, moved)
    inventory.write_text(text, encoding="utf-8")
    fixture_git(root, "add", "tests")
    assert _engine_check(root).returncode == 0
    fixture_git(root, "commit", "-m", "Move a binding test with its inventory entry")
    source = root / moved
    body = source.read_text(encoding="utf-8")
    source.write_text(body.replace("\nrequire_engine()\n", "\n"), encoding="utf-8")
    fixture_git(root, "add", moved)
    source.write_text(body, encoding="utf-8")
    missing = _engine_check(root)
    assert missing.returncode == 1 and moved in missing.stderr
    fixture_git(root, "add", moved)
    assert _engine_check(root).returncode == 0
    fixture_git(root, "rm", moved)
    deleted = _engine_check(root)
    assert deleted.returncode == 1 and moved in deleted.stderr


def test_binding_names_follow_python_identifier_normalisation(tmp_path: Path) -> None:
    """An identifier spelt with a fullwidth letter still calls the maintained gate."""
    root = repository_fixture(tmp_path)
    (root / "tests").mkdir()
    source = root / "tests/test_normalised.py"
    name = "require_engine".replace("r", "\N{FULLWIDTH LATIN SMALL LETTER R}", 1)
    source.write_text(f"from tests.engine_requirement import {name}\n{name}()\n", encoding="utf-8")
    fixture_git(root, "add", "tests/test_normalised.py")
    result = _engine_check(root)
    assert result.returncode == 1
    assert "Unlisted tests: ['tests/test_normalised.py']" in result.stderr


def test_duplicate_binding_entries_cannot_keep_the_same_count(tmp_path: Path) -> None:
    """Report duplicate paths even when the number of inventory entries stays unchanged."""
    root = repository_fixture(tmp_path)
    folder = root / "tests"
    folder.mkdir()
    for name in ("__init__.py", "engine_gate_inventory.py", "engine_gate_provenance.py"):
        shutil.copyfile(REPO_ROOT / "tests" / name, folder / name)
    inventory = folder / "engine_gate_inventory.py"
    first, second = GUARDED_BINDING_FILES[:2]
    text = inventory.read_text(encoding="utf-8").replace(first, second)
    inventory.write_text(text, encoding="utf-8")
    fixture_git(root, "add", "tests")
    result = _engine_check(root)
    assert result.returncode == 1 and "distinct engine binding tests" in result.stderr


def test_binding_check_reports_unreadable_test_sources(tmp_path: Path) -> None:
    """Identify the path when a binding test cannot be read as Python."""
    root = repository_fixture(tmp_path)
    (root / "tests").mkdir()
    source = root / "tests/test_invalid.py"
    source.write_bytes(b"\xff")
    fixture_git(root, "add", "tests/test_invalid.py")
    result = _engine_check(root)
    assert result.returncode == 2
    assert "tests/test_invalid.py" in result.stderr and "UTF-8" in result.stderr
    source.write_text("require_engine(\n", encoding="utf-8")
    fixture_git(root, "add", "tests/test_invalid.py")
    result = _engine_check(root)
    assert result.returncode == 2 and "test_invalid.py" in result.stderr


def test_binding_inventory_refuses_a_link_in_the_index(tmp_path: Path) -> None:
    """A link is a path in Git, never the contents of the file on this machine."""
    root = repository_fixture(tmp_path)
    (root / "tests").mkdir()
    (root / "target").write_bytes(b"../original.py")
    blob = fixture_git(root, "hash-object", "-w", "target")
    fixture_git(root, "update-index", "--add", "--cacheinfo", f"120000,{blob},tests/test_link.py")
    result = _engine_check(root)
    assert result.returncode == 2
    assert "regular, resolved test file: tests/test_link.py" in result.stderr
