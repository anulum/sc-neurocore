# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contract of the coverage exclusions of the package source

"""Pin every coverage exclusion of the package source to an inventory the owner can read.

The owner licensed a coverage pragma on exactly three self-check guards and ruled that every
other exclusion is removed before the push (rulings of 2026-12-01, recorded in
``tests/fixtures/coverage_exclusions.json``). Until then the inventory pins each inline pragma
of ``src`` by file, enclosing function and the digest of the line's code, and the exact
``exclude_lines`` and run ``omit`` lists of ``pyproject.toml``, so an exclusion cannot be added,
moved or removed without the inventory changing in the same commit. A pragma the owner has
licensed but that is not yet written waits under ``licences_pending``, and a line the owner has
licensed for an omitted file but that is not yet in it waits under ``omit_licences_pending``;
each names its recorded ruling and is consumed within fourteen days.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.coverage_exclusion_ratchet import pending_licence_problems
from tools.coverage_scope import source_files

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/coverage_exclusions.json"
PRAGMA = re.compile(r"#\s*pragma:\s*no\s*(?:cover|branch)")


def _code(line: str) -> str | None:
    """Return a line's code before its coverage pragma, or None for a line without one."""
    found = PRAGMA.search(line)
    if found is None:
        return None
    return line[: found.start()].strip()


def _inventory() -> list[dict[str, str]]:
    """Return every inline coverage pragma of ``src`` as path, function and code digest.

    Returns
    -------
    list of dict
        One entry per pragma line, in path and line order: the path below the checkout, the
        innermost enclosing function or class (``<module>`` outside one) and the sha256 of the
        line's code before the pragma.
    """
    # Audit pending sources before staging, without parsing ignored local runtimes.
    rows = []
    for path in source_files(ROOT, "src", include_untracked=True):
        text = path.read_text(encoding="utf-8")
        owners: dict[int, str] = {}
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for number in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    owners[number] = node.name
        for number, line in enumerate(text.splitlines(), 1):
            code = _code(line)
            if code is not None:
                rows.append(
                    {
                        "path": path.relative_to(ROOT).as_posix(),
                        "function": owners.get(number, "<module>"),
                        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                    }
                )
    return rows


def _fixture() -> dict[str, Any]:
    """Return the recorded inventory."""
    recorded: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return recorded


def test_every_inline_pragma_of_the_source_is_in_the_inventory() -> None:
    """The inline pragmas of ``src`` are exactly the recorded ones, in order."""
    current, recorded = _inventory(), _fixture()["pragmas"]
    added = [row for row in current if row not in recorded]
    removed = [row for row in recorded if row not in current]
    assert not added and not removed, {"added": added, "removed": removed}
    assert current == recorded


def test_licensed_pragmas_name_their_invariant() -> None:
    """Each owner-licensed pragma is in the inventory, under a comment naming its invariant."""
    licensed = _fixture()["licensed"]
    assert licensed and len({json.dumps(row, sort_keys=True) for row in licensed}) == len(licensed)
    for row in licensed:
        assert row in _fixture()["pragmas"], row
        lines = (ROOT / row["path"]).read_text(encoding="utf-8").splitlines()
        codes = [_code(line) for line in lines]
        (number,) = [
            index
            for index, code in enumerate(codes)
            if code is not None
            and hashlib.sha256(code.encode("utf-8")).hexdigest() == row["code_sha256"]
        ]
        assert lines[number].endswith("# pragma: no cover - named invariant"), row
        comment = [line.strip() for line in lines[:number]][::-1]
        block = []
        for line in comment:
            if not line.startswith("#"):
                break
            block.append(line)
        assert block and block[-1].startswith("# Named invariant (owner ruling 2026-12-01)"), row


def test_the_configured_exclude_lines_are_the_recorded_ones() -> None:
    """``pyproject.toml`` excludes exactly the recorded line patterns."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["coverage"]["report"]["exclude_lines"] == _fixture()["exclude_lines"]


def test_the_configured_run_omit_list_is_the_recorded_one() -> None:
    """``pyproject.toml`` leaves exactly the recorded paths out of the measured run."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["coverage"]["run"]["omit"] == _fixture()["omit"]


def test_pending_owner_licences_are_recorded_unwritten_and_fresh() -> None:
    """Each pending licence names a recorded ruling, is not yet written and is at most 14 days old."""
    assert pending_licence_problems(_fixture(), datetime.now(UTC), ROOT) == []
